# Евристичні стратегії маршрутизації: LCR, LCR з порогом якості, QBR, оракул, випадковий вибір
from __future__ import annotations

import numpy as np

from agents.reward import expected_reward

N_FEATURES = 5   # [cost_ratio, ASR, ACD, PDD, load] на carrier


# Обирає carrier з мінімальною ціною закупівлі
class BaselineLCRAgent:
    def __init__(self, env):
        self.env = env
        self._prices = np.array([p.base_price for p in env.carrier_profiles])

    def act(self, obs: np.ndarray) -> int:
        return int(np.argmin(self._prices))

    def reset(self):
        # Rate table оновлюється разом із пулом carriers на початку епізоду
        self._prices = np.array([p.base_price for p in self.env.carrier_profiles])


# LCR з порогом ASR
class QualityFloorLCRAgent:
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


# QBR (Quality Based Routing): score = ASR / cost_ratio, без навчання
class QualityBasedRoutingAgent:
    def __init__(self, env):
        self.env = env
        self.n_carriers = env.n_carriers

    def act(self, obs: np.ndarray) -> int:
        m = obs.reshape(self.n_carriers, N_FEATURES)
        return int(np.argmax(m[:, 1] / (m[:, 0] + 1e-3)))

    def reset(self):
        pass


class MyopicOracleAgent:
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


# Рівномірно випадковий вибір carrier
class RandomRoutingAgent:
    def __init__(self, env, seed: int | None = None):
        self.n_carriers = env.n_carriers
        self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self._rng.integers(0, self.n_carriers))

    def reset(self):
        pass
