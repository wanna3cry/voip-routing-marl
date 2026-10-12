"""
Ядро системи підтримки прийняття рішень (СППР) з маршрутизації — п.4.1-4.3 плану.

Зводить в одну систему всі підсистеми:
    сервіс агентів        -> OnlineRouteSelector (IPPO + бюджет часу + ланцюжки + обмеження)
    протокол узгодження   -> координатор пулу в середовищі (coordination="arbiter")
    збір метрик           -> RollingQualityMonitor (ASR/NER/ACD/PDD з результатів викликів)
    рекомендації / план   -> BatchReplanner (пакетний перерахунок за розкладом, пріоритизація)
    аудит                 -> AuditLog (JSONL, перевірка відтворюваності)
    сповіщення            -> AnomalyDetector
    human-in-the-loop     -> FeedbackStore (SQLite) -> обмеження селектора
    дообучення            -> IncrementalUpdater (необов'язково)
Трафік надходить із симулятора (джерело CDR у прототипі); паралельно на тому самому
ринку працює "тіньова" евристика (LCR з порогом ASR), щоб бачити ефект у реальному часі.
Ядро не залежить від веб-фреймворку: його використовують і REST API (service/api.py),
і панель моніторингу (webapp/app.py).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from agents.baseline_lcr import QualityFloorLCRAgent
from env.multi_agent_env import MultiDirectionRoutingEnv
from ops.anomaly import AnomalyDetector
from ops.audit import AuditLog, replay_check
from ops.cdr_metrics import RollingQualityMonitor
from ops.constraints import ContractConstraints
from ops.directions import agent_index, carrier_name, direction_meta
from ops.feedback import FeedbackStore
from ops.route_plan import BatchReplanner, model_fingerprint
from ops.route_selector import IPPOScorer, OnlineRouteSelector

ROOT = Path(__file__).parent.parent
DEFAULT_MODEL = ROOT / "results" / "marl_final_agent.pt"
EPISODE_LENGTH = 200


def traffic_weights(agents: list[str], seed: int, total_per_hour: float = 120_000) -> dict[str, float]:
    """Обсяг трафіку напрямків (спроб/год) за законом Ципфа: кілька великих напрямків і довгий хвіст."""
    rng = np.random.default_rng(seed)
    ranks = rng.permutation(len(agents)) + 1
    w = 1.0 / ranks ** 0.9
    return dict(zip(agents, total_per_hour * w / w.sum()))


class RoutingDSS:
    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL,
        market_seed: int = 5000,
        scenario: str = "stationary",
        coordination: str = "arbiter",
        budget_ms: float = 50.0,
        asr_floor: float | None = None,
        commitments: dict[int, float] | None = None,
        replan_every: int = 25,
        replan_max_directions: int = 10,
        online_update: bool = False,
        feedback_db: Path | str = ":memory:",
        audit_path: Path | str | None = None,
    ):
        import torch
        from agents.ippo import IPPOAgent
        # мала мережа і пакет із 30 спостережень: один потік швидший і стабільніший за багатопотоковість
        torch.set_num_threads(1)
        self.lock = threading.RLock()
        self.agent = IPPOAgent.from_checkpoint(model_path)
        self.model_version = model_fingerprint(model_path)
        n_carriers = self.agent.actor.n_carriers
        n_directions = self.agent.actor.agent_embedding.in_features
        self.market_seed, self.scenario = market_seed, scenario

        def make_env():
            env = MultiDirectionRoutingEnv(n_directions=n_directions, n_carriers=n_carriers,
                                           episode_length=EPISODE_LENGTH, seed=market_seed,
                                           scenario=scenario, coordination=coordination)
            obs, _ = env.reset(seed=market_seed)
            return env, obs

        self.env, self.obs = make_env()
        self.shadow_env, self.shadow_obs = make_env()            # тіньова евристика на тому самому ринку
        self.shadow = QualityFloorLCRAgent(self.shadow_env)
        self.agents = list(self.env.possible_agents)
        self.n_carriers = n_carriers
        self.weights = traffic_weights(self.agents, market_seed)

        self.constraints = ContractConstraints(asr_floor=asr_floor, commitments=dict(commitments or {}))
        self.feedback = FeedbackStore(feedback_db)
        self.feedback.apply_to(self.constraints)
        self.scorer = IPPOScorer(self.agent, self.agents)
        self.selector = OnlineRouteSelector(self.scorer, n_carriers, budget_ms=budget_ms,
                                            constraints=self.constraints, seed=market_seed)
        prices = np.array([p.base_price for p in self.env.carrier_profiles])
        self.replanner = BatchReplanner(self.scorer, prices, self.model_version, interval_steps=replan_every,
                                        max_directions=replan_max_directions, constraints=self.constraints)
        self.monitor = RollingQualityMonitor(n_carriers)
        self.detector = AnomalyDetector(n_carriers)
        self.audit = AuditLog(audit_path, self.model_version, market_seed)
        self.updater = None
        if online_update:
            from ops.online_update import IncrementalUpdater
            self.updater = IncrementalUpdater(self.agent, n_directions)

        self.scorer.probs(self.obs)        # прогрів (перший виклик torch повільніший) до старту обліку часу
        self.t = 0
        self.dir_stats = {a: {"calls": 0.0, "answered": 0.0, "profit": 0.0, "reward": 0.0, "net_fail": 0.0,
                              "failover": 0.0, "last_chain": [], "last_source": ""} for a in self.agents}
        self.series: list[dict] = []
        self.totals = {"ippo": 0.0, "shadow": 0.0}
        self.replanner.replan(0, self.obs)
        self.selector.fallback_plan = self.replanner.plan.chains()

    # ---------------------------------------------------------------- цикл роботи
    @property
    def finished(self) -> bool:
        return not self.env.agents

    def step(self, n: int = 1) -> list:
        """n кроків симуляції: рішення -> виклики -> метрики, аномалії, аудит, план. Повертає нові сповіщення."""
        new_alerts = []
        with self.lock:
            for _ in range(n):
                if self.finished:
                    break
                self.feedback.apply_to(self.constraints)
                obs_before = self.obs
                decisions = self.selector.decide(obs_before)
                ids = {a: self.audit.log_decision(self.t, d, obs_before[a]) for a, d in decisions.items()}
                self.obs, rewards, _, _, infos = self.env.step(self.selector.to_actions(decisions))
                self.selector.record(infos)

                shadow_actions = {a: self.shadow.act(self.shadow_obs[a]) for a in self.shadow_env.agents}
                self.shadow_obs, shadow_rewards, _, _, _ = self.shadow_env.step(shadow_actions)

                self.t += 1
                for a, info in infos.items():
                    self.audit.log_outcome(ids[a], info, rewards[a])
                    s = self.dir_stats[a]
                    s["calls"] += 1
                    s["answered"] += info["call_succeeded"]
                    s["net_fail"] += info["network_fail"]
                    s["failover"] += info["failover"]
                    s["profit"] += info["profit_cents"]
                    s["reward"] += rewards[a]
                    s["last_chain"], s["last_source"] = decisions[a].chain, decisions[a].source
                self.monitor.update_from_infos(infos)
                self.replanner.observe(infos, self.weights)
                load = self.env.shared_load / np.array([p.capacity for p in self.env.carrier_profiles])
                new_alerts += self.detector.update(self.t, infos, load)
                new_alerts += self.detector.update_measured(
                    self.t, np.array([self.env._last_metrics[i][0] for i in range(self.n_carriers)]))

                self.totals["ippo"] += sum(rewards.values())
                self.totals["shadow"] += sum(shadow_rewards.values())
                self.series.append({"крок": self.t,
                                    "IPPO, ц/виклик": float(np.mean(list(rewards.values()))),
                                    "LCR з порогом ASR, ц/виклик": float(np.mean(list(shadow_rewards.values()))),
                                    "сповіщень": len(new_alerts)})

                if self.updater is not None and not self.finished:
                    batch = lambda o: np.stack([self.scorer._make(o[a], self.scorer.index[a], len(self.agents))
                                                for a in self.agents])
                    self.updater.record(batch(obs_before), np.array([infos[a]["carrier_id"] for a in self.agents]),
                                        np.array([rewards[a] for a in self.agents], dtype=np.float32), batch(self.obs))

                if not self.finished and self.replanner.due(self.t):
                    self.replanner.replan(self.t, self.obs)
                    self.selector.fallback_plan = self.replanner.plan.chains()
        return new_alerts

    # ---------------------------------------------------------------- рекомендації
    def recommend(self, direction: str) -> dict:
        """Рекомендація для одного напрямку на поточному стані (без виконання виклику)."""
        with self.lock:
            started = time.perf_counter()
            obs = self.obs[direction]
            probs = self.scorer.probs({direction: obs})[0]
            from ops.constraints import apply_constraints
            asr = obs.reshape(self.n_carriers, 5)[:, 1]
            p = apply_constraints(probs, asr, direction, self.constraints, self.selector.tracker)
            chain = [int(c) for c in np.argsort(-p)[:3]]
            prefix, name = direction_meta(agent_index(direction))
            retail = self.env.retail_rates[direction]
            return {
                "direction": direction, "prefix": prefix, "name": name, "retail_eur_per_min": retail,
                "chain": [{"carrier_id": c, "gateway": carrier_name(c), "probability": float(p[c]),
                           "price_eur_per_min": self.env.carrier_profiles[c].base_price,
                           "margin_eur_per_min": retail - self.env.carrier_profiles[c].base_price,
                           "asr": float(asr[c])} for c in chain],
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model_version": self.model_version, "step": self.t,
            }

    # ---------------------------------------------------------------- стан для панелі і API
    def kpis(self) -> dict:
        calls = sum(s["calls"] for s in self.dir_stats.values()) or 1
        lat = self.selector.stats["latency_ms"]
        return {
            "крок": self.t, "викликів": int(calls if self.t else 0),
            "ASR": sum(s["answered"] for s in self.dir_stats.values()) / calls,
            "прибуток, €": sum(s["profit"] for s in self.dir_stats.values()) / 100,
            "результат IPPO, €": self.totals["ippo"] / 100,
            "результат LCR з порогом, €": self.totals["shadow"] / 100,
            "ефект, €": (self.totals["ippo"] - self.totals["shadow"]) / 100,
            "збої мережі": sum(s["net_fail"] for s in self.dir_stats.values()) / calls,
            "failover": sum(s["failover"] for s in self.dir_stats.values()) / calls,
            "сповіщень": len(self.detector.alerts),
            "версія плану": self.replanner.plan.version if self.replanner.plan else 0,
            "час рішення p95, мс": float(np.percentile(lat, 95)) if lat else 0.0,
            "тайм-аутів": self.selector.stats["timeouts"],
        }

    def directions_table(self) -> pd.DataFrame:
        rows = []
        for a in self.agents:
            s, (prefix, name) = self.dir_stats[a], direction_meta(agent_index(a))
            n = max(s["calls"], 1)
            rows.append({
                "напрямок": a, "префікс": prefix, "назва": name,
                "трафік, спроб/год": round(self.weights[a]),
                "тариф, €/хв": round(self.env.retail_rates[a], 4),
                "ASR": s["answered"] / n, "збої мережі": s["net_fail"] / n,
                "прибуток, ц/виклик": s["profit"] / n,
                "маршрут": " → ".join(carrier_name(c) for c in s["last_chain"]),
                "джерело": s["last_source"],
            })
        return pd.DataFrame(rows).set_index("напрямок")

    def carriers_table(self) -> pd.DataFrame:
        snap = self.monitor.snapshot()
        counts = self.selector.tracker.counts
        total = max(counts.sum(), 1)
        rows = []
        for i, p in enumerate(self.env.carrier_profiles):
            rows.append({
                "carrier": carrier_name(i), "ціна, €/хв": p.base_price, "канали": p.capacity,
                "завантаження": float(self.env.shared_load[i] / p.capacity),
                "частка трафіку": counts[i] / total,
                "ASR (вікно)": snap.loc[i, "ASR"], "NER (вікно)": snap.loc[i, "NER"],
                "PDD (вікно), мс": snap.loc[i, "PDD, мс"],
                "деградував": i in getattr(self.env, "degraded_carriers", []),
            })
        return pd.DataFrame(rows).set_index("carrier")

    def alerts_table(self) -> pd.DataFrame:
        return pd.DataFrame([a.to_dict() for a in reversed(self.detector.alerts)])

    def replay_audit(self, n: int = 50) -> dict:
        """Перевірка відтворюваності останніх n рішень журналу."""
        with self.lock:
            records = [r for r in self.audit.tail(n) if r.get("policy_probs")]
            ok = sum(replay_check(r, self.scorer) for r in records)
            return {"перевірено": len(records), "відтворено": ok}
