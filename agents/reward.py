# Функція винагороди і розіграш результату виклику
from __future__ import annotations

from dataclasses import dataclass

OUTCOME_ANSWERED = "answered"
OUTCOME_NO_ANSWER = "no_answer"
OUTCOME_NETWORK_FAIL = "network_fail"


# Вагові коефіцієнти функції винагороди
@dataclass
class RewardWeights:
    margin_weight: float = 1.0           # вага прибутку з виклику
    network_fail_penalty: float = 20.0   # центів за збій мережі carrier
    pdd_penalty_weight: float = 1.0      # центів за кожну секунду PDD понад поріг
    pdd_threshold_ms: float = 2500.0     # поріг PDD, понад який клієнт помічає затримку


# Прибуток з однієї розмови, євроценти
def call_profit_cents(margin_per_minute: float, acd_sec: float) -> float:
    return margin_per_minute * (acd_sec / 60.0) * 100.0


# Винагорода (євроценти) за один виклик із відомим результатом outcome
def compute_reward(
    margin_per_minute: float,
    acd: float,
    pdd_ms: float,
    outcome: str,
    weights: RewardWeights,
) -> float:
    if outcome == OUTCOME_NETWORK_FAIL:
        return -float(weights.network_fail_penalty)
    if outcome == OUTCOME_NO_ANSWER:
        return 0.0
    profit = weights.margin_weight * call_profit_cents(margin_per_minute, acd)
    pdd_penalty = weights.pdd_penalty_weight * max(0.0, pdd_ms - weights.pdd_threshold_ms) / 1000.0
    return float(profit - pdd_penalty)


# Очікувана винагорода маршруту до розіграшу результату виклику
def expected_reward(
    margin_per_minute: float,
    ner: float,
    answer_rate: float,
    acd: float,
    pdd_ms: float,
    weights: RewardWeights,
) -> float:
    answered_value = compute_reward(margin_per_minute, acd, pdd_ms, OUTCOME_ANSWERED, weights)
    return ner * answer_rate * answered_value - (1.0 - ner) * weights.network_fail_penalty


def draw_outcome(ner: float, answer_rate: float, rng) -> str:
    if rng.random() >= ner:
        return OUTCOME_NETWORK_FAIL
    if rng.random() >= answer_rate:
        return OUTCOME_NO_ANSWER
    return OUTCOME_ANSWERED
