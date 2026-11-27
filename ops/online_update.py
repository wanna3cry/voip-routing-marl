# Інкрементальне донавчання політики за результатами викликів
from __future__ import annotations

import copy

import numpy as np


class IncrementalUpdater:
    def __init__(self, agent, n_agents: int, update_every: int = 25, lr_scale: float = 0.3,
                 n_epochs: int = 2, max_kl: float = 0.02):
        from agents.ippo import RolloutBuffer
        self.agent, self.n_agents = agent, n_agents
        self.update_every, self.max_kl = update_every, max_kl
        self.buffer = RolloutBuffer()
        self.history: list[dict] = []
        self._steps = 0
        agent.n_epochs = n_epochs
        for opt in (agent.actor_opt, agent.critic_opt):
            for g in opt.param_groups:
                g["lr"] *= lr_scale

    def record(self, obs_batch: np.ndarray, actions: np.ndarray, rewards: np.ndarray, next_obs_batch: np.ndarray):
        log_probs = self.agent.log_prob_batch(obs_batch, actions)
        values = self.agent.value_batch(obs_batch)
        self.buffer.add_step(obs_batch, actions, log_probs, values, rewards, np.zeros(len(actions)))
        self._steps += 1
        if self._steps % self.update_every == 0:
            self._update(next_obs_batch)

    def _update(self, next_obs_batch: np.ndarray):
        snapshot = copy.deepcopy(self.agent.state_dict())
        stats = self.agent.update(self.buffer, self.agent.value_batch(next_obs_batch))
        rolled_back = stats["approx_kl"] > self.max_kl
        if rolled_back:
            self.agent.load_state_dict(snapshot)
        self.history.append({"step": self._steps, "approx_kl": stats["approx_kl"],
                             "entropy": stats["entropy"], "rolled_back": rolled_back,
                             "mean_reward": float(np.mean(np.stack(self.buffer.rewards)))})
        self.buffer.clear()
