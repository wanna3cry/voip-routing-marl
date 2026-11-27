# Генерація профілів партнерів і метрик якості маршрутів
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# Розмова утримує канал у середньому CALL_HOLD_STEPS кроків
CALL_HOLD_STEPS = 8.0

# Імовірність, що абонент відповість (залежить від напрямку, не від маршруту)
ANSWER_RATE_RANGE = (0.55, 0.75)


# Статичний профіль оператора-партнера (carrier)
@dataclass
class CarrierProfile:
    carrier_id: int
    base_price: float          # ціна закупівлі (vendor rate), EUR/хв
    base_ner: float            # базовий NER без навантаження
    base_acd: float            # базовий ACD, секунди
    base_pdd: float            # базовий PDD, мс
    capacity: int              # максимальна кількість одночасних каналів
    volatility: float          # коефіцієнт нестабільності якості (0..1)


# Генерує пул carrier-профілів з латентною якістю маршруту q ~ N(0, 1)
def generate_carrier_profiles(
    n_carriers: int,
    rng: np.random.Generator,
    price_quality_corr: float = 0.6,
) -> list[CarrierProfile]:
    profiles = []
    rho = price_quality_corr
    for i in range(n_carriers):
        q = rng.normal()                                   # латентна якість маршруту
        z = rng.normal()                                   # незалежна цінова компонента
        price_factor = rho * q + np.sqrt(1.0 - rho**2) * z
        price = float(np.clip(np.exp(-2.5 + 0.35 * price_factor), 0.005, 0.15))

        ner = float(np.clip(0.86 + 0.06 * q + rng.normal(0, 0.03), 0.50, 0.99))
        pdd = float(np.clip(2200 - 500 * q + rng.normal(0, 300), 300, 6000))
        acd = float(np.clip(rng.normal(loc=180 + 20 * q, scale=35), 30, 600))

        capacity = int(rng.integers(40, 250))
        volatility = float(rng.uniform(0.05, 0.4))
        profiles.append(CarrierProfile(i, price, ner, acd, pdd, capacity, volatility))
    return profiles


# Роздрібний тариф напрямку (rate для клієнта), EUR/хв
def draw_retail_rate(profiles: list[CarrierProfile], rng: np.random.Generator) -> float:
    median_cost = float(np.median([p.base_price for p in profiles]))
    return median_cost * float(rng.uniform(1.15, 1.5))


def draw_answer_rate(rng: np.random.Generator) -> float:
    return float(rng.uniform(*ANSWER_RATE_RANGE))


# Нормалізована ознака ціни для спостереження
def cost_ratio_feature(vendor_price: float, retail_rate: float) -> float:
    return float(min(vendor_price / max(retail_rate, 1e-9), 2.0) / 2.0)


def decay_load(load: np.ndarray) -> np.ndarray:
    return load * (1.0 - 1.0 / CALL_HOLD_STEPS)


def step_quality(
    profile: CarrierProfile,
    current_load: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    load_ratio = np.clip(current_load / max(profile.capacity, 1), 0.0, 1.5)
    overload_penalty = max(0.0, load_ratio - 0.7) * 2.0

    noise_ner = rng.normal(0, profile.volatility * 0.04)
    noise_pdd = rng.normal(0, profile.volatility * 300)

    ner = float(np.clip(profile.base_ner - overload_penalty * 0.3 + noise_ner, 0.0, 1.0))
    acd = float(np.clip(profile.base_acd + rng.normal(0, profile.volatility * 20), 20, 900))
    pdd = float(np.clip(profile.base_pdd + overload_penalty * 2000 + noise_pdd, 100, 10000))
    return ner, acd, pdd
