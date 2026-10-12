"""
DQN (Deep Q-Network) агент — працює на повному continuous state space,
без дискретизації (на відміну від tabular Q-learning).

Архітектура: простий MLP + experience replay + target network
(стандартна DQN-схема, Mnih et al. 2015).
"""
from __future__ import annotations

from collections import deque
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """MLP: obs_dim -> hidden -> hidden -> n_actions (Q-values)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EquivariantQNetwork(nn.Module):
    """
    Перестановочно-еквіваріантна Q-мережа: Q(s, j) = head([φ(x_j), mean_k φ(x_k)]).
    Одна спільна оцінка для кожного carrier за його ознаками + контекст пулу
    (DeepSets, Zaheer et al. 2017). На відміну від плоского MLP, не мусить
    окремо вивчати кожну "позицію" carrier у векторі спостереження.
    """

    def __init__(self, n_carriers: int, n_features: int = 5, hidden_dim: int = 64):
        super().__init__()
        self.n_carriers, self.n_features = n_carriers, n_features
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x.reshape(-1, self.n_carriers, self.n_features))   # (B, N, H)
        ctx = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.head(torch.cat([h, ctx], dim=-1)).squeeze(-1)           # (B, N) Q-values


class ReplayBuffer:
    """Циклічний буфер досвіду для experience replay."""

    def __init__(self, capacity: int = 10_000, seed: int | None = None):
        self.buffer: deque = deque(maxlen=capacity)
        # Власний засіяний генератор: глобальний random не засіяний, і без цього
        # DQN давав різні результати між запусками (порушення відтворюваності, п.3.3)
        self._rng = random.Random(seed)

    def push(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = self._rng.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            np.array(obs, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """
    DQN з target network для стабілізації навчання.

    Target network оновлюється кожні target_update_freq кроків —
    стандартний прийом для уникнення moving-target проблеми.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        device: str = "cpu",
        seed: int | None = None,
        architecture: str = "mlp",   # "mlp" (класичний DQN) або "equivariant"
    ):
        self.n_actions = n_actions
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)

        if seed is not None:
            torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)

        def build() -> nn.Module:
            if architecture == "equivariant":
                return EquivariantQNetwork(n_carriers=n_actions, n_features=obs_dim // n_actions)
            return QNetwork(obs_dim, n_actions, hidden_dim)

        self.q_net = build().to(self.device)
        self.target_net = build().to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_capacity, seed=seed)
        self._step_count = 0

    def act(self, obs: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy вибір дії на основі Q-мережі."""
        if training and self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.n_actions))

        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            q_values = self.q_net(obs_tensor)
            return int(q_values.argmax(dim=1).item())

    def store_transition(self, obs, action, reward, next_obs, done):
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def update(self) -> float | None:
        """
        Один крок навчання на батчі з replay buffer.
        Повертає loss (для логування кривих збіжності, п.3.8).
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(self.batch_size)

        obs_t = torch.FloatTensor(obs).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_obs_t = torch.FloatTensor(next_obs).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Поточні Q-значення для обраних дій
        current_q = self.q_net(obs_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-значення через target network (стабілізація навчання)
        with torch.no_grad():
            max_next_q = self.target_net(next_obs_t).max(dim=1)[0]
            target_q = rewards_t + self.gamma * max_next_q * (1 - dones_t)

        # Huber loss + gradient clipping (Mnih et al. 2015): стійкість до великих TD-помилок,
        # які дає винагорода в євроцентах (±12 за невдалий/прибутковий виклик)
        loss = nn.functional.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._step_count += 1
        if self._step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
