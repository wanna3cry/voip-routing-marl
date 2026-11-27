# Оцінка економічного ефекту
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class EconomicEffect:
    delta_cents: float
    delta_ci: tuple[float, float]
    attempts_per_day: float
    monthly_gain_eur: float
    monthly_gain_ci_eur: tuple[float, float]
    annual_gain_eur: float
    payback_months: float | None
    roi_first_year: float | None
    relative_uplift: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def economic_effect(
    delta_cents: float,
    delta_ci: tuple[float, float],
    attempts_per_day: float,
    implementation_eur: float = 0.0,
    monthly_opex_eur: float = 0.0,
    baseline_cents: float | None = None,
    days_per_month: float = 30.0,
) -> EconomicEffect:
    calls_month = attempts_per_day * days_per_month
    monthly = delta_cents / 100 * calls_month - monthly_opex_eur
    lo, hi = (d / 100 * calls_month - monthly_opex_eur for d in delta_ci)
    payback = implementation_eur / monthly if monthly > 0 and implementation_eur > 0 else None
    roi = (12 * monthly - implementation_eur) / implementation_eur if implementation_eur > 0 else None
    uplift = delta_cents / baseline_cents if baseline_cents else None
    return EconomicEffect(delta_cents, tuple(delta_ci), attempts_per_day, monthly, (lo, hi), 12 * monthly,
                          payback, roi, uplift)
