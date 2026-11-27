# Маршрутні плани: пакетний перерахунок і експорт
from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np

from ops.constraints import ContractConstraints, apply_constraints
from ops.directions import agent_index, carrier_name, direction_meta

N_FEATURES = 5


@dataclass
class PlanEntry:
    direction: str
    prefix: str
    name: str
    priority: int            # 1 = основний маршрут
    carrier_id: int
    gateway: str
    share: float             # частка трафіку напрямку
    price_eur_per_min: float
    expected_asr: float


@dataclass
class RoutePlan:
    version: int
    created_at: str
    model_version: str
    entries: list[PlanEntry] = field(default_factory=list)
    recomputed: list[str] = field(default_factory=list)   # напрямки, перераховані в цій версії

    def chains(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for e in sorted(self.entries, key=lambda e: (e.direction, e.priority)):
            out.setdefault(e.direction, []).append(e.carrier_id)
        return out

    # експорт
    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    # Узагальнена LCR-таблиця: prefix;priority;gateway;share;rate
    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=";")
        w.writerow(["prefix", "direction_name", "priority", "gateway", "share_percent", "vendor_rate_eur_min",
                    "expected_asr", "plan_version", "valid_from"])
        for e in sorted(self.entries, key=lambda e: (e.prefix, e.priority)):
            w.writerow([e.prefix, e.name, e.priority, e.gateway, round(100 * e.share, 1),
                        f"{e.price_eur_per_min:.5f}", round(e.expected_asr, 3), self.version, self.created_at])
        return buf.getvalue()

    # Таблиця dr_rules модуля drouting (Kamailio/OpenSIPS)
    def to_kamailio_dr_rules(self, group_id: int = 1) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["ruleid", "groupid", "prefix", "timerec", "priority", "routeid", "gwlist", "description"])
        for rule_id, (direction, chain) in enumerate(sorted(self.chains().items(), key=lambda kv: agent_index(kv[0])),
                                                     start=1):
            prefix, name = direction_meta(agent_index(direction))
            w.writerow([rule_id, group_id, prefix, "", 0, "", ",".join(carrier_name(c) for c in chain),
                        f"{name}; plan v{self.version}"])
        return buf.getvalue()


# Версія моделі для плану й аудиту: перші 12 символів sha256 файлу ваг
def model_fingerprint(path) -> str:
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        return "heuristic"


# Пріоритет перерахунку напрямку
def direction_priority(volume: dict[str, float], asr_history: dict[str, list[float]]) -> dict[str, float]:
    total = sum(volume.values()) or 1.0
    out = {}
    for d, v in volume.items():
        hist = np.asarray(asr_history.get(d, []), dtype=float)
        cv = float(hist.std() / hist.mean()) if hist.size > 1 and hist.mean() > 0 else 0.0
        out[d] = (v / total) * (1.0 + cv)
    return out


def build_entries(
    direction: str,
    probs: np.ndarray,
    obs: np.ndarray,
    prices: np.ndarray,
    chain_length: int,
    constraints: ContractConstraints | None = None,
) -> list[PlanEntry]:
    n = len(probs)
    asr = obs.reshape(n, N_FEATURES)[:, 1]
    p = apply_constraints(probs, asr, direction, constraints)
    top = [int(c) for c in np.argsort(-p)[:chain_length] if p[c] > 0]
    shares = p[top] / p[top].sum()
    prefix, name = direction_meta(agent_index(direction))
    return [PlanEntry(direction, prefix, name, rank + 1, c, carrier_name(c), float(s), float(prices[c]), float(asr[c]))
            for rank, (c, s) in enumerate(zip(top, shares))]


# Пакетний перерахунок плану за розкладом
class BatchReplanner:
    def __init__(self, scorer, prices: np.ndarray, model_version: str, interval_steps: int = 25,
                 max_directions: int = 10, chain_length: int = 3, constraints: ContractConstraints | None = None):
        self.scorer, self.prices, self.model_version = scorer, prices, model_version
        self.interval_steps, self.max_directions, self.chain_length = interval_steps, max_directions, chain_length
        self.constraints = constraints
        self.plan: RoutePlan | None = None
        self.volume: dict[str, float] = {}
        self.asr_history: dict[str, list[float]] = {}
        self.history: list[dict] = []

    # Накопичує обсяг і ASR напрямків з результатів викликів
    def observe(self, infos: dict, traffic_weight: dict[str, float] | None = None):
        for d, info in infos.items():
            self.volume[d] = self.volume.get(d, 0.0) + (traffic_weight or {}).get(d, 1.0)
            hist = self.asr_history.setdefault(d, [])
            hist.append(float(info["call_succeeded"]))
            del hist[:-200]

    def due(self, step: int) -> bool:
        return self.plan is None or step % self.interval_steps == 0

    def replan(self, step: int, observations: dict[str, np.ndarray], force_all: bool = False) -> RoutePlan:
        agents = list(observations)
        if self.plan is None or force_all:
            chosen = agents
        else:
            # ASR напрямку у вікнах по 20 викликів -> волатильність
            windows = {d: [np.mean(h[i:i + 20]) for i in range(0, len(h) - 19, 20)] for d, h in self.asr_history.items()}
            prio = direction_priority({d: self.volume.get(d, 0.0) for d in agents}, windows)
            chosen = sorted(agents, key=lambda d: -prio[d])[: self.max_directions]

        probs = self.scorer.probs({d: observations[d] for d in chosen})
        new_entries = [e for d, p in zip(chosen, probs)
                       for e in build_entries(d, p, observations[d], self.prices, self.chain_length, self.constraints)]
        kept = [e for e in (self.plan.entries if self.plan else []) if e.direction not in chosen]
        version = (self.plan.version + 1) if self.plan else 1
        self.plan = RoutePlan(version, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              self.model_version, kept + new_entries, list(chosen))
        self.history.append({"step": step, "version": version, "recomputed": len(chosen)})
        return self.plan
