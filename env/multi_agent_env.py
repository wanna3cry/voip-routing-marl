"""
Мультиагентне розширення задачі маршрутизації (PettingZoo ParallelEnv).

- N напрямкових агентів: кожен відповідає за один destination prefix зі СВОЇМ
  роздрібним тарифом і своєю імовірністю відповіді абонентів, і обирає carrier
- Спільний пул carriers з обмеженою capacity: рішення одного напрямку
  впливають на завантаження і якість маршрутів для всіх інших
- Контрактні квоти (п.2.6): якщо carrier заповнений, виклик іде на failover

Це задача з конфліктом за спільний ресурс (congestion game): якщо всі
напрямки одночасно обирають один "найкращий" carrier (herding), він
перевантажується, NER падає, PDD росте, частина викликів іде на failover.

Розширення (за замовчуванням вимкнені, тож основні результати не змінюються):
- scenario (п.3.1): "stationary" | "quality_drop" (у середині епізоду найпривабливіші
  carriers деградують) | "peak_load" (у середній половині епізоду ємність пулу вдвічі менша,
  що еквівалентно подвоєнню трафіку);
- протокол узгодження (п.1.5, п.2.3): дія агента може бути не лише індексом carrier,
  а й RouteRequest із ранжованим ланцюжком маршрутів і ставкою (bid).
  coordination="none": виклики в випадковому порядку, failover по ланцюжку агента, далі
  на найдешевший вільний; coordination="arbiter": координатор пулу обслуговує запити
  в порядку спадання ставки (аукціон за дефіцитну ємність);
- власний ринок через reset(options={"market": ...}) — для walk-forward оцінки (п.3.3).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
from pettingzoo import ParallelEnv

from env.metrics import (
    cost_ratio_feature,
    decay_load,
    draw_answer_rate,
    draw_retail_rate,
    generate_carrier_profiles,
    step_quality,
)
from env.routing_env import ACD_NORM_SEC, PDD_NORM_MS
from agents.reward import (
    OUTCOME_ANSWERED, OUTCOME_NETWORK_FAIL, RewardWeights, call_profit_cents, compute_reward, draw_outcome,
    expected_reward,
)

SCENARIOS = ("stationary", "quality_drop", "peak_load")
COORDINATION_MODES = ("none", "arbiter")

# Параметри сценаріїв (п.3.1)
QUALITY_DROP_CARRIERS = 5        # скільки найпривабливіших carriers деградують
QUALITY_DROP_NER = 0.20          # падіння базового NER
QUALITY_DROP_PDD_MS = 1500.0     # зростання базового PDD
PEAK_CAPACITY_FACTOR = 0.5       # ємність пулу під час піку


@dataclass
class RouteRequest:
    """
    Запит агента-напрямку до координатора пулу (протокол узгодження, п.1.5):
    chain — ранжований ланцюжок carriers (основний, резервні), bid — пріоритет запиту,
    наприклад втрата агента, якщо основний маршрут буде недоступний.
    """
    chain: Sequence[int]
    bid: float = 0.0


@dataclass
class Market:
    """Повний опис ринку для reset(options={"market": Market(...)}) — walk-forward (п.3.3)."""
    carrier_profiles: list
    retail_rates: list[float]          # по одному на напрямок
    answer_rates: list[float]
    quotas: dict[int, int] | None = field(default=None)


class MultiDirectionRoutingEnv(ParallelEnv):
    """
    Паралельне мультиагентне середовище: кожен агент = один напрямок трафіку.

    Спостереження агента: (n_carriers * 5,) — [cost_ratio, ASR, ACD/600, PDD/6000, load_ratio]
    на carrier. cost_ratio і ASR персональні (тариф і поведінка абонентів напрямку),
    ACD, PDD і завантаження спільні — це стан спільного пулу.
    """

    metadata = {"name": "voip_multi_routing_v2"}

    def __init__(
        self,
        n_directions: int = 10,
        n_carriers: int = 15,
        episode_length: int = 200,
        seed: int | None = None,
        reward_weights: RewardWeights | None = None,
        carrier_quotas: dict[int, int] | None = None,
        scenario: str = "stationary",
        coordination: str = "none",
    ):
        assert scenario in SCENARIOS, f"невідомий сценарій {scenario}"
        assert coordination in COORDINATION_MODES, f"невідомий режим координації {coordination}"
        self.scenario = scenario
        self.coordination = coordination
        self.n_directions = n_directions
        self.n_carriers = n_carriers
        self.episode_length = episode_length
        self.reward_weights = reward_weights or RewardWeights()
        self._custom_quotas = carrier_quotas

        self.possible_agents = [f"direction_{i}" for i in range(n_directions)]
        self.agents = self.possible_agents[:]

        self._rng = np.random.default_rng(seed)
        self._new_market()

        self._shared_load = np.zeros(n_carriers, dtype=np.float32)
        self._step_count = 0
        self._last_metrics: dict[int, tuple[float, float, float]] = {}

    def _new_market(self):
        """Новий пул carriers + тарифи і поведінка абонентів напрямків + квоти."""
        self.carrier_profiles = generate_carrier_profiles(self.n_carriers, self._rng)
        self.retail_rates = {a: draw_retail_rate(self.carrier_profiles, self._rng) for a in self.possible_agents}
        self.answer_rates = {a: draw_answer_rate(self._rng) for a in self.possible_agents}
        # Договірні квоти на carrier (контроль обсягових зобов'язань, п.2.6)
        self._carrier_quotas = self._custom_quotas or {
            i: profile.capacity for i, profile in enumerate(self.carrier_profiles)
        }
        self._prices = np.array([p.base_price for p in self.carrier_profiles])
        self._base_profiles = list(self.carrier_profiles)
        self._base_quotas = dict(self._carrier_quotas)

    def _set_market(self, market: Market):
        """Ринок, заданий ззовні (без розіграшу rng)."""
        self.carrier_profiles = list(market.carrier_profiles)
        self.retail_rates = dict(zip(self.possible_agents, market.retail_rates))
        self.answer_rates = dict(zip(self.possible_agents, market.answer_rates))
        self._carrier_quotas = dict(market.quotas) if market.quotas else {
            i: p.capacity for i, p in enumerate(self.carrier_profiles)}
        self._prices = np.array([p.base_price for p in self.carrier_profiles])
        self._base_profiles = list(self.carrier_profiles)
        self._base_quotas = dict(self._carrier_quotas)

    # ---------------------------------------------------------------- сценарії (п.3.1)
    def _attractive_carriers(self, k: int) -> list[int]:
        """k carriers з найбільшою очікуваною винагородою для середнього напрямку (без навантаження)."""
        retail = float(np.mean(list(self.retail_rates.values())))
        answer = float(np.mean(list(self.answer_rates.values())))
        scores = [expected_reward(retail - p.base_price, p.base_ner, answer, p.base_acd, p.base_pdd,
                                  self.reward_weights) for p in self._base_profiles]
        return [int(i) for i in np.argsort(scores)[::-1][:k]]

    def _apply_scenario(self):
        """Події сценарію за номером кроку; викликається до побудови наступного спостереження."""
        t, T = self._step_count, self.episode_length
        if self.scenario == "quality_drop" and t == T // 2:
            for i in self._attractive_carriers(QUALITY_DROP_CARRIERS):
                p = self.carrier_profiles[i]
                self.carrier_profiles[i] = replace(p, base_ner=max(0.3, p.base_ner - QUALITY_DROP_NER),
                                                   base_pdd=p.base_pdd + QUALITY_DROP_PDD_MS)
            self.degraded_carriers = self._attractive_carriers(QUALITY_DROP_CARRIERS)
        elif self.scenario == "peak_load" and t in (T // 4, 3 * T // 4):
            factor = PEAK_CAPACITY_FACTOR if t == T // 4 else 1.0
            for i, base in enumerate(self._base_profiles):
                cap = max(1, int(base.capacity * factor))
                self.carrier_profiles[i] = replace(self.carrier_profiles[i], capacity=cap)
                self._carrier_quotas[i] = max(1, int(self._base_quotas[i] * factor))

    @property
    def in_peak(self) -> bool:
        T = self.episode_length
        return self.scenario == "peak_load" and T // 4 <= self._step_count < 3 * T // 4

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        from gymnasium import spaces
        return spaces.Box(low=0.0, high=1.0, shape=(self.n_carriers * 5,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        from gymnasium import spaces
        return spaces.Discrete(self.n_carriers)

    @property
    def shared_load(self) -> np.ndarray:
        """Поточне завантаження carriers (для візуалізації в демо)."""
        return self._shared_load.copy()

    def _build_observations(self) -> dict[str, np.ndarray]:
        """Спільний стан пулу + персональні колонки cost_ratio і ASR для кожного напрямку."""
        shared = np.zeros((self.n_carriers, 5), dtype=np.float32)
        ner = np.zeros(self.n_carriers, dtype=np.float32)
        self._last_metrics = {}
        for i, profile in enumerate(self.carrier_profiles):
            ner_i, acd, pdd = step_quality(profile, self._shared_load[i], self._rng)
            load_ratio = min(self._shared_load[i] / max(profile.capacity, 1), 1.0)
            shared[i, 2:] = [min(acd / ACD_NORM_SEC, 1.0), min(pdd / PDD_NORM_MS, 1.0), load_ratio]
            ner[i] = ner_i
            self._last_metrics[i] = (ner_i, acd, pdd)

        observations = {}
        for agent in self.agents:
            obs = shared.copy()
            retail = self.retail_rates[agent]
            obs[:, 0] = [cost_ratio_feature(p, retail) for p in self._prices]
            obs[:, 1] = ner * self.answer_rates[agent]
            observations[agent] = obs.flatten()
        return observations

    def reset(self, seed: int | None = None, options: dict | None = None):
        market = (options or {}).get("market")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            if market is None:
                self._new_market()
        if market is not None:
            self._set_market(market)
        # сценарій міг змінити профілі в попередньому епізоді — повертаємо базовий стан ринку
        self.carrier_profiles = list(self._base_profiles)
        self._carrier_quotas = dict(self._base_quotas)
        self.degraded_carriers: list[int] = []

        self.agents = self.possible_agents[:]
        self._shared_load = np.zeros(self.n_carriers, dtype=np.float32)
        self._step_count = 0

        observations = self._build_observations()
        infos = {a: {"retail_rate": self.retail_rates[a], "answer_rate": self.answer_rates[a]} for a in self.agents}
        return observations, infos

    def _has_capacity(self, i: int) -> bool:
        return self._shared_load[i] < self._carrier_quotas.get(i, self.carrier_profiles[i].capacity)

    def step(self, actions: dict):
        """
        Обробляє дії всіх напрямків за один крок. Дія — індекс carrier або RouteRequest.
        Порядок обслуговування: випадковий (rng.permutation, жоден напрямок не має пріоритету)
        або, з координатором пулу, за спаданням ставки. Якщо обраний carrier вичерпав квоту,
        виклик іде по резервному ланцюжку агента, далі на найдешевший carrier з вільною
        квотою (стандартний fallback у routing plan, п.2.3).
        """
        rewards, infos = {}, {}
        terminations = {agent: False for agent in self.agents}

        requests = {a: actions[a] if isinstance(actions[a], RouteRequest) else RouteRequest([int(actions[a])])
                    for a in self.agents}
        order = [self.agents[i] for i in self._rng.permutation(len(self.agents))]
        if self.coordination == "arbiter":
            # стабільне сортування: при рівних ставках лишається випадковий порядок
            order = sorted(order, key=lambda a: -requests[a].bid)

        for agent in order:
            chain = [int(c) for c in requests[agent].chain]
            requested = chain[0]
            action, failover = requested, False
            if not self._has_capacity(action):
                backup = next((c for c in chain[1:] if self._has_capacity(c)), None)
                fallback = backup if backup is not None else self._find_fallback_carrier(action)
                if fallback is not None:
                    action, failover = fallback, True

            profile = self.carrier_profiles[action]
            ner, acd, pdd = self._last_metrics[action]
            answer_rate = self.answer_rates[agent]
            outcome = draw_outcome(ner, answer_rate, self._rng)
            margin = self.retail_rates[agent] - profile.base_price
            rewards[agent] = compute_reward(margin, acd, pdd, outcome, self.reward_weights)

            if outcome == OUTCOME_ANSWERED:
                self._shared_load[action] += 1.0

            infos[agent] = {
                "carrier_id": action,
                "requested_carrier_id": requested,
                "failover": failover,
                "outcome": outcome,
                "call_succeeded": outcome == OUTCOME_ANSWERED,
                "network_fail": outcome == OUTCOME_NETWORK_FAIL,
                "ner": ner, "asr": ner * answer_rate, "acd": acd, "pdd": pdd,
                "retail_rate": self.retail_rates[agent],
                "margin_eur_per_min": margin,
                "profit_cents": call_profit_cents(margin, acd) if outcome == OUTCOME_ANSWERED else 0.0,
            }

        # Завершення частини розмов після обробки кроку
        self._shared_load = decay_load(self._shared_load).astype(np.float32)

        self._step_count += 1
        self._apply_scenario()
        truncated_flag = self._step_count >= self.episode_length
        truncations = {agent: truncated_flag for agent in self.agents}

        observations = self._build_observations()
        if truncated_flag:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def _find_fallback_carrier(self, excluded: int) -> int | None:
        """Найдешевший carrier з вільною квотою, відмінний від excluded (failover, п.2.3)."""
        for i in np.argsort(self._prices):
            i = int(i)
            if i == excluded:
                continue
            if self._has_capacity(i):
                return i
        return None
