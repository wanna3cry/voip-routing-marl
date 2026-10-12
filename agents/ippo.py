"""
IPPO (Independent Proximal Policy Optimization) з parameter sharing —
основний MARL-алгоритм для мультиагентної задачі маршрутизації.

Ключові рішення (кожне виправляє конкретну проблему попередньої версії):

1. Per-agent GAE. Траєкторії зберігаються як масиви (T, n_agents), і GAE
   рахується вздовж часу ОКРЕМО для кожного агента. У плоскому буфері
   переходи 30 агентів перемішані, і bootstrap брав V(s) сусіднього агента
   на тому ж кроці замість V(s') цього агента на наступному.

2. Окремі actor і critic. Спільний trunk + глобальний clip_grad_norm
   призводили до того, що великий градієнт value loss "з'їдав" увесь
   бюджет норми, і політика майже не оновлювалась.

3. Нормалізація value-таргетів (running mean/std, як ValueNorm у MAPPO,
   Yu et al. 2022): critic прогнозує нормалізоване значення, GAE рахується
   на денормалізованому.

4. Перестановочно-еквіваріантна (permutation-equivariant) політика: одна
   спільна мережа оцінює КОЖЕН carrier за його власними ознаками + контекстом
   усього пулу (DeepSets, Zaheer et al. 2017). Carriers між епізодами
   повністю нові, тому має значення не "carrier №7", а його ознаки — це
   той самий принцип, що зробив contextual bandit сильнішим за tabular
   Q-learning, але з нелінійною оцінкою і врахуванням пулу.

Parameter sharing між напрямками + embedding ідентифікатора агента
(Yu et al. 2022; de Witt et al. 2020 — IPPO як сильний baseline для MARL).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

N_CARRIER_FEATURES = 5


def _split_obs(obs: torch.Tensor, n_carriers: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Плаский obs агента -> (ознаки carriers (B, N, 5), one-hot агента (B, n_agents))."""
    carrier_part = obs[:, : n_carriers * N_CARRIER_FEATURES]
    agent_id = obs[:, n_carriers * N_CARRIER_FEATURES :]
    return carrier_part.reshape(-1, n_carriers, N_CARRIER_FEATURES), agent_id


class EquivariantActor(nn.Module):
    """logit_j = head([φ(x_j), mean_k φ(x_k), emb(agent)]) — одна оцінка на carrier."""

    def __init__(self, n_carriers: int, n_agents: int, hidden_dim: int = 64, id_dim: int = 16):
        super().__init__()
        self.n_carriers = n_carriers
        self.encoder = nn.Sequential(
            nn.Linear(N_CARRIER_FEATURES, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.agent_embedding = nn.Linear(n_agents, id_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + id_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # Малий масштаб останнього шару -> майже рівномірна початкова політика
        nn.init.orthogonal_(self.head[-1].weight, gain=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x, agent_id = _split_obs(obs, self.n_carriers)
        h = self.encoder(x)                                     # (B, N, H)
        ctx = h.mean(dim=1, keepdim=True).expand_as(h)          # контекст пулу (B, N, H)
        e = self.agent_embedding(agent_id).unsqueeze(1).expand(-1, self.n_carriers, -1)
        return self.head(torch.cat([h, ctx, e], dim=-1)).squeeze(-1)   # (B, N) logits


class PooledCritic(nn.Module):
    """V(s) = MLP([mean_j ψ(x_j), max_j ψ(x_j), emb(agent)]) — інваріантний до порядку carriers."""

    def __init__(self, n_carriers: int, n_agents: int, hidden_dim: int = 64, id_dim: int = 16):
        super().__init__()
        self.n_carriers = n_carriers
        self.encoder = nn.Sequential(
            nn.Linear(N_CARRIER_FEATURES, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.agent_embedding = nn.Linear(n_agents, id_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + id_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x, agent_id = _split_obs(obs, self.n_carriers)
        h = self.encoder(x)
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values, self.agent_embedding(agent_id)], dim=-1)
        return self.head(pooled).squeeze(-1)


class RunningMeanStd:
    """Running-статистика для нормалізації value-таргетів (ValueNorm)."""

    def __init__(self, eps: float = 1e-4):
        self.mean, self.var, self.count = 0.0, 1.0, eps

    def update(self, x: np.ndarray):
        batch_mean, batch_var, batch_count = float(x.mean()), float(x.var()), x.size
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.var, self.count = m2 / total, total

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var) + 1e-8)


class RolloutBuffer:
    """Траєкторії всіх агентів за епізод як масиви (T, n_agents, ...) — GAE рахується per-agent."""

    def __init__(self):
        self.obs, self.actions, self.log_probs = [], [], []
        self.values, self.rewards, self.dones = [], [], []

    def add_step(self, obs, actions, log_probs, values, rewards, dones):
        """Один крок середовища для всіх агентів одночасно; всі аргументи — масиви довжини n_agents."""
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(actions, dtype=np.int64))
        self.log_probs.append(np.asarray(log_probs, dtype=np.float32))
        self.values.append(np.asarray(values, dtype=np.float32))
        self.rewards.append(np.asarray(rewards, dtype=np.float32))
        self.dones.append(np.asarray(dones, dtype=np.float32))

    def clear(self):
        self.__init__()

    def __len__(self) -> int:
        return len(self.rewards) * (len(self.rewards[0]) if self.rewards else 0)

    def compute_returns_and_advantages(
        self, last_values: np.ndarray, gamma: float, gae_lambda: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        GAE (Schulman et al. 2016) вздовж осі часу, незалежно для кожного агента:
            δ_t = r_t + γ V(s_{t+1}) (1 - done_t) - V(s_t)
            A_t = δ_t + γ λ (1 - done_t) A_{t+1}
        """
        rewards = np.stack(self.rewards)            # (T, n_agents)
        values = np.stack(self.values)
        dones = np.stack(self.dones)
        T = rewards.shape[0]
        advantages = np.zeros_like(rewards)
        last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
        for t in reversed(range(T)):
            next_values = last_values if t == T - 1 else values[t + 1]
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_values * non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return returns.reshape(-1), advantages.reshape(-1)


class IPPOAgent:
    """PPO з parameter sharing, окремими actor/critic і нормалізацією value-таргетів."""

    def __init__(
        self,
        n_carriers: int,
        n_agents: int,
        hidden_dim: int = 64,
        actor_lr: float = 5e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.9,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        n_epochs: int = 4,
        batch_size: int = 512,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
        seed: int | None = None,
    ):
        self.gamma, self.gae_lambda, self.clip_eps = gamma, gae_lambda, clip_eps
        self.entropy_coef, self.n_epochs, self.batch_size = entropy_coef, n_epochs, batch_size
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        self.actor = EquivariantActor(n_carriers, n_agents, hidden_dim).to(self.device)
        self.critic = PooledCritic(n_carriers, n_agents, hidden_dim).to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.value_norm = RunningMeanStd()

    # --- inference -------------------------------------------------------
    def _values(self, obs_t: torch.Tensor) -> torch.Tensor:
        """Денормалізоване V(s) у євроцентах."""
        return self.critic(obs_t) * self.value_norm.std + self.value_norm.mean

    def act_batch(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Стохастичний вибір для всіх агентів одним forward pass: (actions, log_probs, values)."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            dist = Categorical(logits=self.actor(obs_t))
            actions = dist.sample()
            return (
                actions.cpu().numpy(),
                dist.log_prob(actions).cpu().numpy(),
                self._values(obs_t).cpu().numpy(),
            )

    def act_batch_deterministic(self, obs_batch: np.ndarray) -> np.ndarray:
        """Argmax по logits — без exploration (для eval)."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            return torch.argmax(self.actor(obs_t), dim=-1).cpu().numpy()

    def probs_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        """Розподіл політики над carriers (B, N) — для ланцюжків маршрутів і плану маршрутів."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            return torch.softmax(self.actor(obs_t), dim=-1).cpu().numpy()

    def log_prob_batch(self, obs_batch: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """log π(a|s) поточної політики для заданих дій (онлайн-дообучення)."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            dist = Categorical(logits=self.actor(obs_t))
            return dist.log_prob(torch.as_tensor(actions, device=self.device)).cpu().numpy()

    def value_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            return self._values(obs_t).cpu().numpy()

    # --- training --------------------------------------------------------
    def update(self, buffer: RolloutBuffer, last_values: np.ndarray) -> dict[str, float]:
        """PPO-оновлення: clipped surrogate для actor, MSE на нормалізованих таргетах для critic."""
        returns, advantages = buffer.compute_returns_and_advantages(last_values, self.gamma, self.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.value_norm.update(returns)
        norm_returns = (returns - self.value_norm.mean) / self.value_norm.std

        obs = torch.as_tensor(np.concatenate(buffer.obs), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.concatenate(buffer.actions), device=self.device)
        old_log_probs = torch.as_tensor(np.concatenate(buffer.log_probs), device=self.device)
        returns_t = torch.as_tensor(norm_returns, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)

        n = obs.shape[0]
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n_updates = 0
        for _ in range(self.n_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                if idx.numel() < 2:
                    continue

                dist = Categorical(logits=self.actor(obs[idx]))
                new_log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()
                log_ratio = new_log_probs - old_log_probs[idx]
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                self.actor_opt.zero_grad()
                (policy_loss - self.entropy_coef * entropy).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                value_loss = nn.functional.mse_loss(self.critic(obs[idx]), returns_t[idx])
                self.critic_opt.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                with torch.no_grad():
                    stats["approx_kl"] += float(((ratio - 1) - log_ratio).mean())
                    stats["clip_frac"] += float(((ratio - 1).abs() > self.clip_eps).float().mean())
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                n_updates += 1

        return {k: v / max(n_updates, 1) for k, v in stats.items()}

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "value_norm": (self.value_norm.mean, self.value_norm.var, self.value_norm.count),
        }

    def load_state_dict(self, state: dict):
        """Відновлює ваги actor/critic і статистику ValueNorm зі збереженого стану."""
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.value_norm.mean, self.value_norm.var, self.value_norm.count = state["value_norm"]

    @classmethod
    def from_checkpoint(cls, path, device: str = "cpu") -> "IPPOAgent":
        """Завантажує навчену модель з results/marl_final_agent.pt (weights_only — безпечне читання)."""
        state = torch.load(path, map_location=device, weights_only=True)
        agent = cls(n_carriers=int(state["n_carriers"]), n_agents=int(state["n_directions"]), device=device)
        agent.load_state_dict(state)
        return agent


def make_agent_obs(shared_obs: np.ndarray, agent_index: int, n_agents: int) -> np.ndarray:
    """Доповнює спостереження напрямку one-hot ідентифікатором агента (parameter sharing)."""
    agent_id = np.zeros(n_agents, dtype=np.float32)
    agent_id[agent_index] = 1.0
    return np.concatenate([shared_obs, agent_id])
