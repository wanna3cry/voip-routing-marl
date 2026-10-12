"""
Онлайн-вибір маршруту в межах часового бюджету (п.2.1) з резервними ланцюжками (п.2.3).

Для кожного виклику напрямку формується ранжований ланцюжок carriers:
основний маршрут (вибір політики) + резервні (наступні за ймовірністю політики).
Якщо інференс політики не вклався в бюджет часу (софтсвіч чекає відповідь
обмежений час), рішення береться з резервного плану: останнього пакетного плану
маршрутів (п.2.4) або LCR з порогом ASR, порахованого з того самого спостереження.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from env.multi_agent_env import RouteRequest
from ops.constraints import CommitmentTracker, ContractConstraints, apply_constraints

N_FEATURES = 5
SOURCE_POLICY = "політика"
SOURCE_TIMEOUT = "резервний план (тайм-аут)"
SOURCE_PINNED = "закріплено оператором"


@dataclass
class RouteDecision:
    direction: str
    chain: list[int]                 # основний + резервні carriers
    source: str                      # звідки рішення: політика / резервний план / оператор
    latency_ms: float                # час прийняття рішення для всього пакета викликів
    bid: float = 0.0                 # пріоритет запиту для координатора пулу
    probs: list[float] = field(default_factory=list)        # розподіл після обмежень (для пояснення)
    policy_probs: list[float] = field(default_factory=list) # сирий розподіл політики (для відтворення в аудиті)

    @property
    def carrier(self) -> int:
        return self.chain[0]


class IPPOScorer:
    """Політика IPPO як функція спостереження -> розподіл над carriers."""

    def __init__(self, agent, agent_names: list[str]):
        from agents.ippo import make_agent_obs
        self.agent, self._make = agent, make_agent_obs
        self.index = {a: i for i, a in enumerate(agent_names)}
        self.n_agents = len(agent_names)

    def probs(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        batch = np.stack([self._make(observations[a], self.index[a], self.n_agents) for a in observations])
        return self.agent.probs_batch(batch)


def floor_lcr_chain(obs: np.ndarray, n_carriers: int, asr_floor: float = 0.55, length: int = 3) -> list[int]:
    """Резервний ланцюжок: carriers з ASR не нижче порогу за зростанням ціни, далі решта за ціною."""
    m = obs.reshape(n_carriers, N_FEATURES)
    cost, asr = m[:, 0], m[:, 1]
    passing = asr >= asr_floor
    if not passing.any():
        passing = asr >= np.median(asr)
    order = sorted(range(n_carriers), key=lambda c: (not passing[c], cost[c]))
    return order[:length]


class OnlineRouteSelector:
    def __init__(
        self,
        scorer,
        n_carriers: int,
        budget_ms: float = 50.0,
        chain_length: int = 3,
        constraints: ContractConstraints | None = None,
        deterministic: bool = False,
        seed: int = 0,
        fallback_plan: dict[str, list[int]] | None = None,
        simulated_delay_ms: float = 0.0,
    ):
        self.scorer, self.n_carriers = scorer, n_carriers
        self.budget_ms, self.chain_length = budget_ms, chain_length
        self.constraints = constraints
        self.tracker = CommitmentTracker(n_carriers)
        self.deterministic = deterministic
        self.fallback_plan = fallback_plan or {}
        self.simulated_delay_ms = simulated_delay_ms   # для перевірки поведінки при повільному інференсі
        self._rng = np.random.default_rng(seed)
        self.stats = {"decisions": 0, "timeouts": 0, "latency_ms": []}

    def _fallback(self, agent: str, obs: np.ndarray) -> list[int]:
        return self.fallback_plan.get(agent) or floor_lcr_chain(obs, self.n_carriers, length=self.chain_length)

    def decide(self, observations: dict[str, np.ndarray]) -> dict[str, RouteDecision]:
        """Рішення для всіх напрямків, що мають виклик на цьому кроці (один пакет інференсу)."""
        agents = list(observations)
        started = time.perf_counter()
        probs = self.scorer.probs(observations)
        if self.simulated_delay_ms:
            time.sleep(self.simulated_delay_ms / 1000)
        latency = (time.perf_counter() - started) * 1000
        timed_out = latency > self.budget_ms

        decisions = {}
        for i, agent in enumerate(agents):
            obs = observations[agent]
            if timed_out:
                chain = self._fallback(agent, obs)
                decisions[agent] = RouteDecision(agent, chain, SOURCE_TIMEOUT, latency)
                continue
            asr = obs.reshape(self.n_carriers, N_FEATURES)[:, 1]
            p = apply_constraints(probs[i], asr, agent, self.constraints, self.tracker)
            first = int(np.argmax(p)) if self.deterministic else int(self._rng.choice(self.n_carriers, p=p))
            rest = [int(c) for c in np.argsort(-p) if c != first and p[c] > 0][: self.chain_length - 1]
            bid = float(p[first] - (p[rest[0]] if rest else 0.0))
            source = SOURCE_PINNED if self.constraints and agent in self.constraints.pinned else SOURCE_POLICY
            decisions[agent] = RouteDecision(agent, [first] + rest, source, latency, bid, np.round(p, 5).tolist(),
                                             np.round(probs[i], 5).tolist())

        self.stats["decisions"] += len(agents)
        self.stats["timeouts"] += len(agents) if timed_out else 0
        self.stats["latency_ms"].append(latency)
        return decisions

    @staticmethod
    def to_actions(decisions: dict[str, RouteDecision]) -> dict[str, RouteRequest]:
        """Рішення -> запити до середовища/координатора пулу."""
        return {a: RouteRequest(d.chain, d.bid) for a, d in decisions.items()}

    def record(self, infos: dict):
        """Фактичні маршрути після кроку (для обліку зобов'язань за обсягом)."""
        for info in infos.values():
            self.tracker.record(info["carrier_id"])
