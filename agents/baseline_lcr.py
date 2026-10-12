"""
Евристичні (ненавчувані) стратегії маршрутизації — точки відліку для RL (п.3 плану).

- BaselineLCRAgent — Least Cost Routing: найдешевший carrier (базова логіка білінгових систем)
- QualityFloorLCRAgent — LCR з порогом якості: найдешевший серед carriers з ASR не нижче
  порогу. Саме так працює більшість реальних routing-планів: LCR як основна логіка,
  маршрути з низьким ASR автоматично понижуються
- QualityBasedRoutingAgent — QBR: score = ASR / ціна за фіксованою формулою
- MyopicOracleAgent — жадібний вибір за ОЧІКУВАНИМ прибутком із привілейованим доступом
  до формули винагороди, тарифу, імовірності відповіді і поточного NER. Привілейований
  орієнтир, а не конкурент: у мультиагентній задачі він не бачить дій інших напрямків
- RandomRoutingAgent — рівномірно випадковий вибір (нижня межа)

Усі, крім oracle, використовують лише те, що є у спостереженні або в rate table.
"""
from __future__ import annotations

import numpy as np

from agents.reward import expected_reward

N_FEATURES = 5   # [cost_ratio, ASR, ACD, PDD, load] на carrier


class BaselineLCRAgent:
    """Обирає carrier з мінімальною ціною закупівлі — ігнорує якість і завантаження."""

    def __init__(self, env):
        self.env = env
        self._prices = np.array([p.base_price for p in env.carrier_profiles])

    def act(self, obs: np.ndarray) -> int:
        return int(np.argmin(self._prices))

    def reset(self):
        # Rate table оновлюється разом із пулом carriers на початку епізоду
        self._prices = np.array([p.base_price for p in self.env.carrier_profiles])


class QualityFloorLCRAgent:
    """
    LCR з порогом ASR: кандидати — carriers з поточним ASR >= asr_floor; серед них найдешевший.
    Якщо жоден не проходить поріг (напрямок з низькою відповідністю абонентів),
    кандидати — верхня половина carriers за ASR.
    """

    def __init__(self, env, asr_floor: float = 0.55):
        self.env = env
        self.n_carriers = env.n_carriers
        self.asr_floor = asr_floor

    def act(self, obs: np.ndarray) -> int:
        m = obs.reshape(self.n_carriers, N_FEATURES)
        cost, asr = m[:, 0], m[:, 1]
        candidates = np.flatnonzero(asr >= self.asr_floor)
        if candidates.size == 0:
            candidates = np.flatnonzero(asr >= np.median(asr))
        return int(candidates[np.argmin(cost[candidates])])

    def reset(self):
        pass


class QualityBasedRoutingAgent:
    """QBR (Quality Based Routing): score = ASR / cost_ratio, без навчання."""

    def __init__(self, env):
        self.env = env
        self.n_carriers = env.n_carriers

    def act(self, obs: np.ndarray) -> int:
        m = obs.reshape(self.n_carriers, N_FEATURES)
        return int(np.argmax(m[:, 1] / (m[:, 0] + 1e-3)))

    def reset(self):
        pass


class MyopicOracleAgent:
    """
    Обирає carrier з максимальною очікуваною винагородою на поточному кроці:
    E[R] = NER * P(відп.) * (прибуток - PDD-штраф) - (1 - NER) * штраф_за_збій.
    Для MultiDirectionRoutingEnv потрібно передати agent_name (тариф і P(відп.) напрямку).
    """

    def __init__(self, env, agent_name: str | None = None):
        self.env = env
        self.agent_name = agent_name

    def _direction(self) -> tuple[float, float]:
        if self.agent_name is None:
            return self.env.retail_rate, self.env.answer_rate
        return self.env.retail_rates[self.agent_name], self.env.answer_rates[self.agent_name]

    def act(self, obs: np.ndarray) -> int:
        retail, answer_rate = self._direction()
        weights = self.env.reward_weights
        scores = []
        for i, p in enumerate(self.env.carrier_profiles):
            ner, acd, pdd = self.env._last_metrics[i]
            scores.append(expected_reward(retail - p.base_price, ner, answer_rate, acd, pdd, weights))
        return int(np.argmax(scores))

    def reset(self):
        pass


class RandomRoutingAgent:
    """Рівномірно випадковий вибір carrier."""

    def __init__(self, env, seed: int | None = None):
        self.n_carriers = env.n_carriers
        self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self._rng.integers(0, self.n_carriers))

    def reset(self):
        pass
