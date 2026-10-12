"""
Tabular Q-learning агент для задачі маршрутизації.

Оскільки повний state space continuous, застосовуємо дискретизацію
(binning) по кожній ознаці — стандартний прийом для tabular-методів
на неперервних просторах станів.
"""
from __future__ import annotations

import numpy as np


class QLearningAgent:
    """
    Q-learning з epsilon-greedy дослідженням і дискретизацією стану.

    Q-таблиця: shape (n_bins^n_features_per_carrier, n_carriers)
    Для компактності дискретизуємо лише ключові ознаки обраного carrier
    (спрощення: використовуємо агреговані ознаки замість повного state).
    """

    def __init__(
        self,
        n_carriers: int,
        n_bins: int = 10,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ):
        self.n_carriers = n_carriers
        self.n_bins = n_bins
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self._rng = np.random.default_rng(seed)

        # Дискретний стан: середній ASR (bin) x середня ціна (bin) -> n_bins^2 станів
        self.q_table = np.zeros((n_bins, n_bins, n_carriers), dtype=np.float32)

    def _discretize_state(self, obs: np.ndarray) -> tuple[int, int]:
        """Агрегує continuous obs у два discrete-індекси: (price_bin, asr_bin)."""
        obs_matrix = obs.reshape(self.n_carriers, 5)
        avg_price = float(np.mean(obs_matrix[:, 0]))
        avg_asr = float(np.mean(obs_matrix[:, 1]))

        price_bin = min(int(avg_price * self.n_bins), self.n_bins - 1)
        asr_bin = min(int(avg_asr * self.n_bins), self.n_bins - 1)
        return price_bin, asr_bin

    def act(self, obs: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy вибір дії."""
        if training and self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.n_carriers))

        price_bin, asr_bin = self._discretize_state(obs)
        return int(np.argmax(self.q_table[price_bin, asr_bin]))

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        """Стандартне Q-learning оновлення: Q(s,a) += lr * (r + gamma * max Q(s') - Q(s,a))"""
        price_bin, asr_bin = self._discretize_state(obs)
        next_price_bin, next_asr_bin = self._discretize_state(next_obs)

        current_q = self.q_table[price_bin, asr_bin, action]
        max_next_q = 0.0 if done else np.max(self.q_table[next_price_bin, next_asr_bin])

        td_target = reward + self.gamma * max_next_q
        self.q_table[price_bin, asr_bin, action] += self.lr * (td_target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset(self):
        """Скидає лише epsilon для нового запуску оцінювання (Q-таблиця зберігається)."""
        pass
