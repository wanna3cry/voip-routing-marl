"""
Логіка інтерактивних демонстрацій для комісії (без Streamlit, щоб її можна було тестувати).

1. live_training — навчання IPPO "наживо" на зменшеному ринку: після кожного епізоду
   повертає прибуток IPPO і прибуток евристик на ТОМУ САМОМУ ринку.
2. SideBySideSimulation — навчена модель (results/marl_final_agent.pt) і обрана
   евристика маршрутизують виклики на однакових ринках крок за кроком.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from env.multi_agent_env import MultiDirectionRoutingEnv
from agents.baseline_lcr import BaselineLCRAgent, QualityBasedRoutingAgent, QualityFloorLCRAgent

BASELINES = {
    "LCR": BaselineLCRAgent,
    "LCR з порогом ASR": QualityFloorLCRAgent,
    "QBR": QualityBasedRoutingAgent,
}
LIVE_MARKET_OFFSET = 200_000   # ринки демо не перетинаються з ринками навчання/оцінки


def heuristic_episode(name: str, n_directions: int, n_carriers: int, episode_length: int, market_seed: int) -> float:
    """Середня винагорода (ц/виклик) евристики за один епізод на заданому ринку."""
    env = MultiDirectionRoutingEnv(n_directions=n_directions, n_carriers=n_carriers,
                                   episode_length=episode_length, seed=market_seed)
    observations, _ = env.reset(seed=market_seed)
    policy = BASELINES[name](env)
    policy.reset()
    rewards = []
    while env.agents:
        observations, step_rewards, _, _, _ = env.step({a: policy.act(observations[a]) for a in env.agents})
        rewards.extend(step_rewards.values())
    return float(np.mean(rewards))


def live_training(
    n_directions: int = 6,
    n_carriers: int = 10,
    episode_length: int = 60,
    n_episodes: int = 80,
    seed: int = 0,
) -> Iterator[dict]:
    """
    Навчає IPPO з нуля і після кожного епізоду повертає словник:
    episode, ippo, lcr, lcr_floor (ц/виклик на однаковому ринку), entropy.
    Менший batch_size, ніж в основному експерименті: у маленькому ринку за епізод
    лише n_directions * episode_length переходів.
    """
    import torch
    from agents.ippo import IPPOAgent, RolloutBuffer, make_agent_obs

    torch.manual_seed(seed)
    env = MultiDirectionRoutingEnv(n_directions=n_directions, n_carriers=n_carriers,
                                   episode_length=episode_length, seed=seed)
    agent = IPPOAgent(n_carriers=n_carriers, n_agents=n_directions, batch_size=128, actor_lr=1e-3, seed=seed)
    index = {a: i for i, a in enumerate(env.possible_agents)}
    buffer = RolloutBuffer()

    for ep in range(n_episodes):
        market = LIVE_MARKET_OFFSET + 1000 * seed + ep
        observations, _ = env.reset(seed=market)
        agents = list(env.possible_agents)
        ep_rewards = []
        while env.agents:
            obs = np.stack([make_agent_obs(observations[a], index[a], n_directions) for a in agents])
            actions, log_probs, values = agent.act_batch(obs)
            observations, rewards, _, _, _ = env.step({a: int(x) for a, x in zip(agents, actions)})
            step_rewards = np.array([rewards[a] for a in agents], dtype=np.float32)
            buffer.add_step(obs, actions, log_probs, values, step_rewards, np.zeros(len(agents)))
            ep_rewards.extend(step_rewards.tolist())
        last_obs = np.stack([make_agent_obs(observations[a], index[a], n_directions) for a in agents])
        stats = agent.update(buffer, agent.value_batch(last_obs))
        buffer.clear()

        yield {
            "episode": ep + 1,
            "ippo": float(np.mean(ep_rewards)),
            "lcr": heuristic_episode("LCR", n_directions, n_carriers, episode_length, market),
            "lcr_floor": heuristic_episode("LCR з порогом ASR", n_directions, n_carriers, episode_length, market),
            "entropy": stats["entropy"],
        }


def load_trained_agent(path: Path):
    """Навчена модель IPPO або None, якщо файлу немає."""
    if not Path(path).exists():
        return None
    from agents.ippo import IPPOAgent
    return IPPOAgent.from_checkpoint(path)


class SideBySideSimulation:
    """
    Два однакові ринки (той самий seed): на одному маршрутизує навчена модель IPPO,
    на іншому обрана евристика. Збирає накопичений прибуток, ASR, failover і
    завантаження carriers після кожного кроку.
    """

    def __init__(self, agent, baseline_name: str, market_seed: int, episode_length: int = 200):
        from agents.ippo import make_agent_obs
        self._make_agent_obs = make_agent_obs
        self.agent = agent
        n_carriers = agent.actor.n_carriers
        n_directions = agent.actor.agent_embedding.in_features
        self.n_directions = n_directions

        def make_env():
            env = MultiDirectionRoutingEnv(n_directions=n_directions, n_carriers=n_carriers,
                                           episode_length=episode_length, seed=market_seed)
            obs, _ = env.reset(seed=market_seed)
            return env, obs

        self.env_rl, self.obs_rl = make_env()
        self.env_b, self.obs_b = make_env()
        self.baseline_name = baseline_name
        self.baseline = BASELINES[baseline_name](self.env_b)
        self.baseline.reset()
        self.index = {a: i for i, a in enumerate(self.env_rl.possible_agents)}

        self.t = 0
        self.totals = {"rl": _empty_totals(), "b": _empty_totals()}
        self.history: list[dict] = []
        self.choices = {"rl": np.zeros(n_carriers, dtype=int), "b": np.zeros(n_carriers, dtype=int)}
        self.last_choices = {"rl": np.zeros(n_carriers, dtype=int), "b": np.zeros(n_carriers, dtype=int)}

    @property
    def finished(self) -> bool:
        return not self.env_rl.agents

    def step(self, n: int = 1):
        for _ in range(n):
            if self.finished:
                return
            agents = list(self.env_rl.agents)
            obs = np.stack([self._make_agent_obs(self.obs_rl[a], self.index[a], self.n_directions) for a in agents])
            actions, _, _ = self.agent.act_batch(obs)   # стохастична політика, як у фінальній оцінці
            self.obs_rl, r_rl, _, _, info_rl = self.env_rl.step({a: int(x) for a, x in zip(agents, actions)})

            b_actions = {a: self.baseline.act(self.obs_b[a]) for a in self.env_b.agents}
            self.obs_b, r_b, _, _, info_b = self.env_b.step(b_actions)

            self.t += 1
            for key, rewards, infos in (("rl", r_rl, info_rl), ("b", r_b, info_b)):
                _accumulate(self.totals[key], rewards, infos)
                self.last_choices[key] = np.bincount([i["carrier_id"] for i in infos.values()],
                                                     minlength=len(self.choices[key]))
                self.choices[key] += self.last_choices[key]
            self.history.append({
                "крок": self.t,
                "IPPO, €": self.totals["rl"]["reward_cents"] / 100,
                f"{self.baseline_name}, €": self.totals["b"]["reward_cents"] / 100,
            })

    def summary(self) -> pd.DataFrame:
        """Підсумкові показники обох стратегій на поточний момент."""
        rows = []
        for key, name in (("rl", "IPPO"), ("b", self.baseline_name)):
            t = self.totals[key]
            n = max(t["calls"], 1)
            rows.append({
                "стратегія": name,
                "викликів": t["calls"],
                "результат, €": round(t["reward_cents"] / 100, 2),
                "ц/виклик": round(t["reward_cents"] / n, 2),
                "ASR": round(t["answered"] / n, 3),
                "збої мережі": round(t["network_fail"] / n, 3),
                "failover": round(t["failover"] / n, 3),
            })
        return pd.DataFrame(rows).set_index("стратегія")

    def carriers_table(self) -> pd.DataFrame:
        """Стан пулу carriers: ціна, базова якість, завантаження і кількість викликів у кожній стратегії."""
        rows = []
        for i, p in enumerate(self.env_rl.carrier_profiles):
            rows.append({
                "carrier": i,
                "ціна, €/хв": round(p.base_price, 4),
                "NER": round(p.base_ner, 3),
                "PDD, мс": int(p.base_pdd),
                "канали": p.capacity,
                "завантаження IPPO, %": round(100 * self.env_rl.shared_load[i] / p.capacity, 1),
                f"завантаження {self.baseline_name}, %": round(100 * self.env_b.shared_load[i] / p.capacity, 1),
                "викликів IPPO (останній крок)": int(self.last_choices["rl"][i]),
                f"викликів {self.baseline_name} (останній крок)": int(self.last_choices["b"][i]),
            })
        return pd.DataFrame(rows).set_index("carrier")


def _empty_totals() -> dict:
    return {"calls": 0, "reward_cents": 0.0, "answered": 0, "network_fail": 0, "failover": 0}


def _accumulate(totals: dict, rewards: dict, infos: dict):
    for agent, info in infos.items():
        totals["calls"] += 1
        totals["reward_cents"] += rewards[agent]
        totals["answered"] += info["call_succeeded"]
        totals["network_fail"] += info["network_fail"]
        totals["failover"] += info["failover"]
