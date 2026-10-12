"""
Контроль договірних обмежень (п.2.6 плану) і ручних обмежень оператора (п.4.5).

- квоти (максимум одночасних каналів) контролює середовище/софтсвіч: при вичерпанні — failover;
- поріг якості: carriers з ASR нижче порогу виключаються з розподілу політики
  (якщо поріг не проходить жоден — обмеження не застосовується, щоб не лишити напрямок без маршруту);
- зобов'язання за обсягом (commit deals): carrier має отримати не менше частки викликів за період;
  поки фактична частка відстає від цільової, ймовірність carrier піднімається до "ціль + відставання";
- блокування (напрямок, carrier) і закріплення маршруту — рішення оператора з панелі (HITL).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContractConstraints:
    asr_floor: float | None = None                         # мінімальний ASR маршруту
    commitments: dict[int, float] = field(default_factory=dict)   # carrier -> мінімальна частка викликів
    blocked: set[tuple[str, int]] = field(default_factory=set)    # (напрямок, carrier) заблоковані оператором
    pinned: dict[str, int] = field(default_factory=dict)           # напрямок -> закріплений carrier


class CommitmentTracker:
    """Фактичні обсяги по carriers за поточний період (для зобов'язань за обсягом)."""

    def __init__(self, n_carriers: int):
        self.counts = np.zeros(n_carriers)

    @property
    def total(self) -> float:
        return float(self.counts.sum())

    def record(self, carrier: int):
        self.counts[carrier] += 1

    def deficit(self, commitments: dict[int, float]) -> dict[int, float]:
        """Відставання фактичної частки від цільової (0, якщо зобов'язання виконується)."""
        total = self.total
        return {c: max(0.0, share - (self.counts[c] / total if total else 0.0)) for c, share in commitments.items()}

    def fulfilment(self, commitments: dict[int, float]) -> dict[int, float]:
        """Фактична частка / цільова частка для кожного зобов'язання."""
        total = max(self.total, 1.0)
        return {c: float(self.counts[c] / total / share) for c, share in commitments.items() if share > 0}


def apply_constraints(
    probs: np.ndarray,
    asr: np.ndarray,
    direction: str,
    constraints: ContractConstraints | None,
    tracker: CommitmentTracker | None = None,
) -> np.ndarray:
    """Коригує розподіл політики над carriers відповідно до обмежень; результат — нормований розподіл."""
    if constraints is None:
        return probs
    p = np.asarray(probs, dtype=np.float64).copy()
    n = len(p)

    if direction in constraints.pinned:
        out = np.zeros(n)
        out[constraints.pinned[direction]] = 1.0
        return out

    allowed = np.ones(n, dtype=bool)
    for d, c in constraints.blocked:
        if d == direction and 0 <= c < n:
            allowed[c] = False
    committed = np.zeros(n, dtype=bool)
    for c in constraints.commitments:
        committed[c] = allowed[c]
    if constraints.asr_floor is not None:
        # договірне зобов'язання сильніше за внутрішній поріг якості: committed carriers лишаються доступними
        quality_ok = allowed & ((asr >= constraints.asr_floor) | committed)
        if quality_ok.any():
            allowed = quality_ok
    if not allowed.any():          # оператор заблокував усе — лишаємо політику без змін
        return probs

    p = np.where(allowed, p, 0.0)
    p = p / p.sum() if p.sum() > 0 else allowed / allowed.sum()

    if constraints.commitments and tracker is not None:
        # бажана ймовірність = цільова частка + поточне відставання (усуває залишкову похибку
        # пропорційного регулювання: при відставанні carrier отримує більше за ціль, поки не наздожене)
        deficit = tracker.deficit(constraints.commitments)
        desired = {c: min(constraints.commitments[c] + deficit[c], 0.9)
                   for c in constraints.commitments if allowed[c] and deficit[c] > 0}
        need = {c: max(p[c], d) for c, d in desired.items()}
        fixed = sum(need.values())
        if 0 < fixed < 1:
            others = [i for i in range(n) if i not in need]
            rest = p[others].sum()
            if rest > 0:
                p[others] *= (1.0 - fixed) / rest
            for c, v in need.items():
                p[c] = v
    return p / p.sum()
