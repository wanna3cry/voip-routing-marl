"""
Симуляційне середовище для задачі динамічної маршрутизації VoIP-трафіку.

Сумісне з Gymnasium API. Один епізод = один напрямок (destination prefix)
з фіксованим роздрібним тарифом і своєю імовірністю відповіді абонента;
агент на кожному кроці обирає carrier для наступного виклику. Без конкуренції
за capacity (1 виклик/крок); конкуренцію моделює env/multi_agent_env.py.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.metrics import (
    CarrierProfile,
    cost_ratio_feature,
    decay_load,
    draw_answer_rate,
    draw_retail_rate,
    generate_carrier_profiles,
    step_quality,
)
from agents.reward import (
    OUTCOME_ANSWERED, OUTCOME_NETWORK_FAIL, RewardWeights, call_profit_cents, compute_reward, draw_outcome,
)

ACD_NORM_SEC = 600.0     # нормування ACD для спостереження
PDD_NORM_MS = 6000.0     # нормування PDD для спостереження


class VoipRoutingEnv(gym.Env):
    """
    Спостереження (на carrier): [cost_ratio, ASR, ACD/600, PDD/6000, load_ratio] — 5 ознак,
      cost_ratio = (ціна / тариф) / 2 у [0, 1]; 0.5 = нульова маржа;
      ASR = поточний NER carrier * імовірність відповіді на цьому напрямку.
    Повний стан = конкатенація по всіх carriers: shape (n_carriers * 5,)

    Дія: Discrete(n_carriers) — індекс обраного маршруту.
    Винагорода: прибуток/збиток виклику в євроцентах (agents/reward.py).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_carriers: int = 15,
        episode_length: int = 200,
        seed: int | None = None,
        reward_weights: RewardWeights | None = None,
    ):
        super().__init__()
        self.n_carriers = n_carriers
        self.episode_length = episode_length
        self.reward_weights = reward_weights or RewardWeights()

        self._rng = np.random.default_rng(seed)
        self._new_market()

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(n_carriers * 5,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_carriers)

        self._current_load = np.zeros(n_carriers, dtype=np.float32)
        self._step_count = 0
        self._last_metrics: dict[int, tuple[float, float, float]] = {}

    def _new_market(self):
        """Новий ринок: пул carriers, тариф напрямку, імовірність відповіді абонента."""
        self.carrier_profiles: list[CarrierProfile] = generate_carrier_profiles(self.n_carriers, self._rng)
        self.retail_rate: float = draw_retail_rate(self.carrier_profiles, self._rng)
        self.answer_rate: float = draw_answer_rate(self._rng)

    def _get_obs(self) -> np.ndarray:
        """Вектор спостереження; кешує поточні NER/ACD/PDD для розіграшу результату на цьому кроці."""
        obs = np.zeros((self.n_carriers, 5), dtype=np.float32)
        for i, profile in enumerate(self.carrier_profiles):
            ner, acd, pdd = step_quality(profile, self._current_load[i], self._rng)
            obs[i] = [
                cost_ratio_feature(profile.base_price, self.retail_rate),
                ner * self.answer_rate,
                min(acd / ACD_NORM_SEC, 1.0),
                min(pdd / PDD_NORM_MS, 1.0),
                min(self._current_load[i] / max(profile.capacity, 1), 1.0),
            ]
            self._last_metrics[i] = (ner, acd, pdd)
        return obs.flatten()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            # Новий seed = новий ринок
            self._rng = np.random.default_rng(seed)
            self._new_market()

        self._current_load = np.zeros(self.n_carriers, dtype=np.float32)
        self._step_count = 0
        self._last_metrics = {}

        obs = self._get_obs()
        info = {"carrier_profiles": self.carrier_profiles, "retail_rate": self.retail_rate,
                "answer_rate": self.answer_rate}
        return obs, info

    def step(self, action: int):
        """Маршрутизує виклик на обраний carrier, розігрує результат, рахує винагороду."""
        assert self.action_space.contains(action), f"Invalid action: {action}"

        profile = self.carrier_profiles[action]
        ner, acd, pdd = self._last_metrics[action]
        outcome = draw_outcome(ner, self.answer_rate, self._rng)
        margin = self.retail_rate - profile.base_price   # маржа: тариф напрямку - ціна carrier
        reward = compute_reward(margin, acd, pdd, outcome, self.reward_weights)

        # Завершення частини розмов; нова розмова займає канал
        self._current_load = decay_load(self._current_load)
        if outcome == OUTCOME_ANSWERED:
            self._current_load[action] += 1.0

        self._step_count += 1
        truncated = self._step_count >= self.episode_length

        obs = self._get_obs()
        info = {
            "carrier_id": action,
            "outcome": outcome,
            "call_succeeded": outcome == OUTCOME_ANSWERED,
            "network_fail": outcome == OUTCOME_NETWORK_FAIL,
            "ner": ner,
            "asr": ner * self.answer_rate,
            "acd": acd,
            "pdd": pdd,
            "margin_eur_per_min": margin,
            "profit_cents": call_profit_cents(margin, acd) if outcome == OUTCOME_ANSWERED else 0.0,
        }
        return obs, reward, False, truncated, info
