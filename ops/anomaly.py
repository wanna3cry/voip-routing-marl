"""
Підсистема сповіщень про аномалії трафіку (п.4.6 плану).

Для кожного carrier ведуться дві експоненційні ковзні середні (EWMA) по спробах:
швидка (реагує за десятки викликів) і повільна (базовий рівень). Аномалія —
коли швидка відхиляється від повільної більше ніж на z стандартних похибок
(контрольна карта EWMA, Roberts 1959). Типи сповіщень:
- ner_drop: зростання частки збоїв мережі carrier — за CDR (результати викликів через carrier)
  або за потоком вимірювань якості маршруту (тестові виклики / моніторинг NER), який є
  і для carriers без трафіку;
- pdd_spike: зростання затримки встановлення з'єднання;
- overload: завантаження каналів carrier понад поріг кілька кроків поспіль;
- asr_drop: падіння ASR напрямку (усіх його викликів, незалежно від carrier).
Після сповіщення діє пауза (cooldown), щоб не дублювати однакові сповіщення.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

KIND_TEXT = {
    "ner_drop": "зростання збоїв мережі",
    "pdd_spike": "зростання PDD",
    "overload": "перевантаження каналів",
    "asr_drop": "падіння ASR напрямку",
}


@dataclass
class Alert:
    step: int
    kind: str
    entity: str            # "carrier 7" або "direction_3"
    severity: str          # "увага" | "критично"
    value: float
    baseline: float
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


class _Ewma:
    """Пара EWMA (швидка/повільна) для одного ряду."""

    def __init__(self, fast: float, slow: float):
        self.fast_a, self.slow_a = fast, slow
        self.fast = self.slow = None
        self.slow_var = 0.0
        self.n = 0

    def update(self, x: float, warmup: int = 60):
        if self.n < warmup:
            # розігрів: обидві середні = звичайне середнє перших спостережень (без старту з 0 або 1)
            self.n += 1
            prev = self.slow if self.slow is not None else 0.0
            self.slow = prev + (float(x) - prev) / self.n
            self.fast = self.slow
            self.slow_var += ((float(x) - prev) * (float(x) - self.slow) - self.slow_var) / self.n
            return
        else:
            self.fast += self.fast_a * (x - self.fast)
            delta = x - self.slow
            self.slow += self.slow_a * delta
            self.slow_var = (1 - self.slow_a) * (self.slow_var + self.slow_a * delta * delta)
        self.n += 1

    def stderr_fast(self, binary: bool) -> float:
        """Стандартне відхилення швидкої EWMA навколо базового рівня."""
        var = self.slow * (1 - self.slow) if binary else self.slow_var
        return float(np.sqrt(max(var, 1e-6) * self.fast_a / (2 - self.fast_a)))


class AnomalyDetector:
    def __init__(self, n_carriers: int, z: float = 4.0, fast: float = 0.1, slow: float = 0.005,
                 min_attempts: int = 60, cooldown: int = 25, overload_ratio: float = 0.9, overload_steps: int = 3):
        self.n_carriers, self.z, self.min_attempts, self.cooldown = n_carriers, z, min_attempts, cooldown
        self.overload_ratio, self.overload_steps = overload_ratio, overload_steps
        self.net_fail = [_Ewma(fast, slow) for _ in range(n_carriers)]
        self.pdd = [_Ewma(fast, slow) for _ in range(n_carriers)]
        self.direction_asr: dict[str, _Ewma] = {}
        self.measured_ner = [_Ewma(0.3, slow) for _ in range(n_carriers)]   # вимірювання раз на крок
        self._fast, self._slow = fast, slow
        self._overload_run = np.zeros(n_carriers, dtype=int)
        self._last_alert: dict[tuple[str, str], int] = {}
        self.alerts: list[Alert] = []

    def _emit(self, step: int, kind: str, entity: str, value: float, baseline: float, critical: bool) -> Alert | None:
        key = (kind, entity)
        if step - self._last_alert.get(key, -10**9) < self.cooldown:
            return None
        self._last_alert[key] = step
        alert = Alert(step, kind, entity, "критично" if critical else "увага", round(value, 4), round(baseline, 4),
                      f"{entity}: {KIND_TEXT[kind]} ({value:.3g} проти звичних {baseline:.3g})")
        self.alerts.append(alert)
        return alert

    def update_measured(self, step: int, ner: np.ndarray) -> list[Alert]:
        """Потік вимірювань NER кожного carrier (раз на крок, незалежно від трафіку)."""
        new = []
        for c, x in enumerate(ner):
            e = self.measured_ner[c]
            e.update(float(x), warmup=20)
            if e.n >= 20:
                dev = e.slow - e.fast
                if dev > self.z * e.stderr_fast(binary=False) and dev > 0.05:
                    new.append(self._emit(step, "ner_drop", f"carrier {c}", e.fast, e.slow, dev > 0.15))
        return [a for a in new if a is not None]

    def update(self, step: int, infos: dict, load_ratio: np.ndarray | None = None) -> list[Alert]:
        """Оновлення результатами викликів одного кроку; повертає нові сповіщення."""
        new: list[Alert | None] = []
        touched = set()
        for direction, info in infos.items():
            c = int(info["carrier_id"])
            touched.add(c)
            self.net_fail[c].update(float(info["network_fail"]))
            self.pdd[c].update(float(info["pdd"]))
            asr = self.direction_asr.setdefault(direction, _Ewma(self._fast / 2, self._slow))
            asr.update(float(info["call_succeeded"]))
            if asr.n >= self.min_attempts:
                dev = asr.slow - asr.fast
                if dev > self.z * asr.stderr_fast(binary=True):
                    new.append(self._emit(step, "asr_drop", direction, asr.fast, asr.slow, dev > 0.2))

        for c in touched:
            nf, pdd = self.net_fail[c], self.pdd[c]
            if nf.n >= self.min_attempts:
                dev = nf.fast - nf.slow
                if dev > self.z * nf.stderr_fast(binary=True) and dev > 0.05:
                    new.append(self._emit(step, "ner_drop", f"carrier {c}", 1 - nf.fast, 1 - nf.slow, dev > 0.15))
                dev = pdd.fast - pdd.slow
                if dev > self.z * pdd.stderr_fast(binary=False) and dev > 400:
                    new.append(self._emit(step, "pdd_spike", f"carrier {c}", pdd.fast, pdd.slow, dev > 1200))

        if load_ratio is not None:
            over = load_ratio >= self.overload_ratio
            self._overload_run = np.where(over, self._overload_run + 1, 0)
            for c in np.flatnonzero(self._overload_run == self.overload_steps):
                new.append(self._emit(step, "overload", f"carrier {int(c)}", float(load_ratio[c]),
                                      self.overload_ratio, load_ratio[c] >= 1.0))
        return [a for a in new if a is not None]
