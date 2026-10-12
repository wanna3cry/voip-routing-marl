"""
Лінійний contextual bandit (п.1.8 плану, окремо від tabular Q-learning) —
оцінює кожен carrier за ЙОГО ВЛАСНИМИ ознаками через спільну лінійну функцію,
на відміну від tabular Q-learning (agents/q_learning.py), де стан дискретизується
через усереднені по всіх carriers price/ASR і тому не розрізняє конкретні маршрути.

Score(carrier) = w · x_carrier + b, де x_carrier = [price_norm, asr, acd_norm, pdd_norm, load]
Вибір дії: argmax по score серед усіх carriers (epsilon-greedy для дослідження).
Навчання: SGD на squared error між передбаченим score і фактичною винагородою
(стандартний підхід для linear contextual bandits, спрощена версія LinUCB без UCB-бонусу).

Це значно простіша модель за DQN (без прихованих шарів, без урахування
часової динаміки/завантаження через епізод), тому очікувано програє DQN,
але має суттєво перевершити tabular Q-learning — хороший проміжний результат
для порівняння репрезентаційної потужності методів (баланс складність/якість).
"""
from __future__ import annotations

import numpy as np


class ContextualBanditAgent:
    """Лінійний contextual bandit зі спільними вагами по всіх carriers (arms)."""

    def __init__(
        self,
        n_carriers: int,
        n_features: int = 5,
        learning_rate: float = 0.05,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        l2_reg: float = 1e-4,
        seed: int | None = None,
    ):
        self.n_carriers = n_carriers
        self.n_features = n_features
        self.lr = learning_rate
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.l2_reg = l2_reg
        self._rng = np.random.default_rng(seed)

        # Спільні ваги (не per-carrier!) — саме це дозволяє узагальнювати
        # на carriers, чий id не має стабільного значення між епізодами
        self.weights = self._rng.normal(0, 0.01, size=n_features)
        self.bias = 0.0

    def _scores(self, obs: np.ndarray) -> np.ndarray:
        """Рахує score для кожного carrier окремо за його власними ознаками."""
        x = obs.reshape(self.n_carriers, self.n_features)
        return x @ self.weights + self.bias

    def act(self, obs: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy вибір carrier з найвищим передбаченим score."""
        if training and self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.n_carriers))
        scores = self._scores(obs)
        return int(np.argmax(scores))

    def update(self, obs: np.ndarray, action: int, reward: float):
        """
        SGD-крок: мінімізуємо (predicted_score - reward)^2 для ОБРАНОГО carrier.
        Це класичне linear regression bandit update (контекст тільки обраної дії
        несе сигнал про отриману винагороду).
        """
        x = obs.reshape(self.n_carriers, self.n_features)[action]
        predicted = float(x @ self.weights + self.bias)
        error = predicted - reward

        grad_w = error * x + self.l2_reg * self.weights
        grad_b = error

        self.weights -= self.lr * grad_w
        self.bias -= self.lr * grad_b

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset(self):
        """Скидає лише epsilon для чистої оцінки (ваги зберігаються між еpizodes)."""
        pass
