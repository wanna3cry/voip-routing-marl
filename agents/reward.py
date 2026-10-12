"""
Єдина точка істини для функції винагороди (reward function).

Не дублювати цю логіку в агентах — завжди імпортувати звідси, щоб усі
алгоритми (LCR, QBR, Q-learning, bandit, DQN, IPPO) оцінювались однаково.

Винагорода — економічний результат одного виклику в ЄВРОЦЕНТАХ. Результат
виклику має три варіанти (як у CDR білінгової системи):

    абонент відповів:   R = margin_weight * (тариф - ціна carrier) * ACD/60 * 100
                            - pdd_penalty_weight * max(0, PDD - поріг) / 1000
    не відповів/зайнято: R = 0      (дзвінок не тарифікується ні клієнту, ні carrier;
                                     від маршруту це не залежить)
    збій мережі carrier: R = -network_fail_penalty
                                    (SLA-штрафи, повторні спроби клієнта, репутація)

Маржа може бути від'ємною: виклик через дорогий carrier продається у збиток.
"""
from __future__ import annotations

from dataclasses import dataclass

OUTCOME_ANSWERED = "answered"
OUTCOME_NO_ANSWER = "no_answer"
OUTCOME_NETWORK_FAIL = "network_fail"


@dataclass
class RewardWeights:
    """Вагові коефіцієнти функції винагороди — об'єкт дослідження п.3.6 (чутливість)."""
    margin_weight: float = 1.0           # вага прибутку з виклику
    network_fail_penalty: float = 20.0   # центів за збій мережі carrier
    pdd_penalty_weight: float = 1.0      # центів за кожну секунду PDD понад поріг
    pdd_threshold_ms: float = 2500.0     # поріг PDD, понад який клієнт помічає затримку


def call_profit_cents(margin_per_minute: float, acd_sec: float) -> float:
    """Прибуток з однієї розмови, євроценти."""
    return margin_per_minute * (acd_sec / 60.0) * 100.0


def compute_reward(
    margin_per_minute: float,
    acd: float,
    pdd_ms: float,
    outcome: str,
    weights: RewardWeights,
) -> float:
    """Винагорода (євроценти) за один виклик із відомим результатом outcome."""
    if outcome == OUTCOME_NETWORK_FAIL:
        return -float(weights.network_fail_penalty)
    if outcome == OUTCOME_NO_ANSWER:
        return 0.0
    profit = weights.margin_weight * call_profit_cents(margin_per_minute, acd)
    pdd_penalty = weights.pdd_penalty_weight * max(0.0, pdd_ms - weights.pdd_threshold_ms) / 1000.0
    return float(profit - pdd_penalty)


def expected_reward(
    margin_per_minute: float,
    ner: float,
    answer_rate: float,
    acd: float,
    pdd_ms: float,
    weights: RewardWeights,
) -> float:
    """
    Очікувана винагорода маршруту до розіграшу результату виклику:
    E[R] = NER * P(відп.) * R(відповів) - (1 - NER) * штраф.
    Використовується myopic-oracle і для калібрування моделі.
    """
    answered_value = compute_reward(margin_per_minute, acd, pdd_ms, OUTCOME_ANSWERED, weights)
    return ner * answer_rate * answered_value - (1.0 - ner) * weights.network_fail_penalty


def draw_outcome(ner: float, answer_rate: float, rng) -> str:
    """Розігрує результат виклику: спершу мережа carrier, потім поведінка абонента."""
    if rng.random() >= ner:
        return OUTCOME_NETWORK_FAIL
    if rng.random() >= answer_rate:
        return OUTCOME_NO_ANSWER
    return OUTCOME_ANSWERED
