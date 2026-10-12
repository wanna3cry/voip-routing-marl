"""
Параметризоване навчання IPPO і розширена оцінка політик.

Використовується експериментами, яким потрібно багато прогонів з різними
налаштуваннями (чутливість п.3.6, Парето п.3.7, сценарії п.3.1, walk-forward п.3.3).
Основний прогін (experiments/train_marl.py) лишається окремим і незмінним,
щоб його результати відтворювались біт-у-біт.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from agents.reward import RewardWeights, compute_reward
from env.multi_agent_env import MultiDirectionRoutingEnv
from experiments.marl_common import EPISODE_LENGTH, EVAL_SEED_OFFSET, N_CARRIERS, N_DIRECTIONS, N_EVAL_EPISODES


def obs_batch(observations: dict, agents: list[str], index: dict[str, int], n_agents: int) -> np.ndarray:
    """Спостереження всіх агентів + one-hot ідентифікатор -> (n_agents, obs_dim)."""
    from agents.ippo import make_agent_obs
    return np.stack([make_agent_obs(observations[a], index[a], n_agents) for a in agents])


def ippo_act_fn(agent, env: MultiDirectionRoutingEnv, deterministic: bool = False):
    """Обгортка IPPO під інтерфейс observations -> actions."""
    index = {a: i for i, a in enumerate(env.possible_agents)}

    def act(observations: dict) -> dict:
        agents = list(observations.keys())
        obs = obs_batch(observations, agents, index, env.n_directions)
        if deterministic:
            acts = agent.act_batch_deterministic(obs)
        else:
            acts, _, _ = agent.act_batch(obs)
        return {a: int(x) for a, x in zip(agents, acts)}
    return act


def train_ippo(
    n_episodes: int,
    seed: int,
    weights: RewardWeights | None = None,
    agent_kwargs: dict | None = None,
    env_kwargs: dict | None = None,
    market_offset: int = 0,
    log_every: int = 50,
    agent=None,
):
    """
    Навчає IPPO (або донавчає переданого agent) на n_episodes нових ринках
    seeds market_offset..market_offset+n_episodes-1. Повертає (agent, крива навчання).
    """
    import torch
    from agents.ippo import IPPOAgent, RolloutBuffer

    env = MultiDirectionRoutingEnv(n_directions=N_DIRECTIONS, n_carriers=N_CARRIERS, episode_length=EPISODE_LENGTH,
                                   seed=seed, reward_weights=weights or RewardWeights(), **(env_kwargs or {}))
    index = {a: i for i, a in enumerate(env.possible_agents)}
    if agent is None:
        torch.manual_seed(seed)
        agent = IPPOAgent(n_carriers=N_CARRIERS, n_agents=N_DIRECTIONS, seed=seed, **(agent_kwargs or {}))
    buffer, curve, started = RolloutBuffer(), [], time.time()

    for ep in range(n_episodes):
        observations, _ = env.reset(seed=market_offset + ep)
        agents = list(env.possible_agents)
        ep_rewards = []
        while env.agents:
            obs = obs_batch(observations, agents, index, N_DIRECTIONS)
            actions, log_probs, values = agent.act_batch(obs)
            observations, rewards, _, _, _ = env.step({a: int(x) for a, x in zip(agents, actions)})
            step_rewards = np.array([rewards[a] for a in agents], dtype=np.float32)
            buffer.add_step(obs, actions, log_probs, values, step_rewards, np.zeros(len(agents)))
            ep_rewards.extend(step_rewards.tolist())
        stats = agent.update(buffer, agent.value_batch(obs_batch(observations, agents, index, N_DIRECTIONS)))
        buffer.clear()
        curve.append({"episode": ep, "mean_reward": float(np.mean(ep_rewards)), "entropy": stats["entropy"]})
        if log_every and (ep % log_every == 0 or ep == n_episodes - 1):
            print(f"    ep={ep:4d} reward={curve[-1]['mean_reward']:6.2f} entropy={stats['entropy']:.3f} "
                  f"({time.time() - started:.0f}s)", flush=True)
    return agent, curve


def evaluate_detailed(
    env: MultiDirectionRoutingEnv,
    act_fn: Callable[[dict], dict],
    on_reset: Callable[[], None] | None = None,
    extra_weights: dict[str, RewardWeights] | None = None,
    n_episodes: int = N_EVAL_EPISODES,
    seed_offset: int = EVAL_SEED_OFFSET,
    on_step: Callable[[dict, dict], None] | None = None,
) -> dict:
    """
    Як marl_common.evaluate_policy, але додатково:
    - винагорода за альтернативними вагами (один і той самий прогін, перерахунок з info) — п.3.6;
    - розподіл трафіку за ціновими квінтилями carriers і частка топ-3 carriers — п.3.8;
    - середній розмір failover і частка "непрямих" (не першого вибору) маршрутів.
    """
    extra_weights = extra_weights or {}
    rewards, profits, episode_means = [], [], []
    extra = {k: [] for k in extra_weights}
    answered = network_fail = failover = loss_making = total = 0
    price_quintile = np.zeros(5)
    top3_shares = []

    for ep in range(n_episodes):
        observations, _ = env.reset(seed=seed_offset + ep)
        if on_reset is not None:
            on_reset()
        quintile_of = np.zeros(env.n_carriers, dtype=int)
        quintile_of[np.argsort(env._prices)] = np.arange(env.n_carriers) * 5 // env.n_carriers
        counts = np.zeros(env.n_carriers)
        ep_rewards = []
        while env.agents:
            actions = act_fn(observations)
            observations, step_rewards, _, _, infos = env.step(actions)
            if on_step is not None:
                on_step(step_rewards, infos)
            for agent, info in infos.items():
                ep_rewards.append(step_rewards[agent])
                profits.append(info["profit_cents"])
                for k, w in extra_weights.items():
                    extra[k].append(compute_reward(info["margin_eur_per_min"], info["acd"], info["pdd"],
                                                   info["outcome"], w))
                total += 1
                answered += info["call_succeeded"]
                network_fail += info["network_fail"]
                failover += info["failover"]
                loss_making += info["margin_eur_per_min"] < 0
                counts[info["carrier_id"]] += 1
                price_quintile[quintile_of[info["carrier_id"]]] += 1
        rewards.extend(ep_rewards)
        episode_means.append(float(np.mean(ep_rewards)))
        top3_shares.append(float(np.sort(counts)[-3:].sum() / counts.sum()))

    return {
        "mean_step_reward": float(np.mean(rewards)),
        "std_episode_mean": float(np.std(episode_means)),
        "asr": answered / max(total, 1),
        "network_fail_rate": network_fail / max(total, 1),
        "failover_rate": failover / max(total, 1),
        "mean_profit_cents": float(np.mean(profits)),
        "loss_making_share": loss_making / max(total, 1),
        "traffic_by_price_quintile": (price_quintile / max(total, 1)).tolist(),
        "top3_carrier_share": float(np.mean(top3_shares)),
        "reward_under": {k: float(np.mean(v)) for k, v in extra.items()},
        "episode_means": episode_means,
        "n_samples": total,
    }
