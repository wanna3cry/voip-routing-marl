"""
Спільні налаштування і протокол оцінювання для мультиагентних експериментів.

Усі політики (random, LCR, LCR з порогом ASR, QBR, myopic oracle, IPPO) оцінюються ОДНІЄЮ функцією
на ОДНИХ і тих самих ринках (seeds 1000..1000+N_EVAL_EPISODES-1), яких IPPO
не бачив під час навчання (навчання — seeds 0..N_TRAINING_EPISODES-1).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from env.multi_agent_env import MultiDirectionRoutingEnv
from agents.reward import RewardWeights

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# --- Масштаб симуляції (однаковий для навчання і для baseline) ---
N_CARRIERS = 25
N_DIRECTIONS = 30
EPISODE_LENGTH = 200
SEED = 42
EVAL_SEED_OFFSET = 1000
N_EVAL_EPISODES = 30


def make_env() -> MultiDirectionRoutingEnv:
    return MultiDirectionRoutingEnv(
        n_directions=N_DIRECTIONS,
        n_carriers=N_CARRIERS,
        episode_length=EPISODE_LENGTH,
        seed=SEED,
        reward_weights=RewardWeights(),
    )


def evaluate_policy(
    env: MultiDirectionRoutingEnv,
    act_fn: Callable[[dict[str, np.ndarray]], dict[str, int]],
    on_reset: Callable[[], None] | None = None,
    n_episodes: int = N_EVAL_EPISODES,
    seed_offset: int = EVAL_SEED_OFFSET,
) -> dict:
    """
    act_fn: observations -> actions для всіх живих агентів.
    on_reset: викликається після кожного env.reset (оновити rate table тощо).

    Метрики (на один виклик): mean_step_reward (євроценти), asr (частка розмов),
    network_fail_rate (частка збоїв мережі carrier), failover_rate,
    mean_profit_cents (прибуток без штрафів, середнє по всіх викликах; без розмови = 0),
    loss_making_share (частка викликів через carrier, дорожчий за тариф).
    """
    rewards, profits = [], []
    answered = network_fail = failover = loss_making = total = 0
    episode_means = []

    for ep in range(n_episodes):
        observations, _ = env.reset(seed=seed_offset + ep)
        if on_reset is not None:
            on_reset()
        ep_rewards = []
        while env.agents:
            observations, step_rewards, _, _, infos = env.step(act_fn(observations))
            for agent, info in infos.items():
                ep_rewards.append(step_rewards[agent])
                profits.append(info["profit_cents"])
                total += 1
                answered += info["call_succeeded"]
                network_fail += info["network_fail"]
                failover += info["failover"]
                loss_making += info["margin_eur_per_min"] < 0
        rewards.extend(ep_rewards)
        episode_means.append(float(np.mean(ep_rewards)))

    return {
        "mean_step_reward": float(np.mean(rewards)),
        "std_episode_mean": float(np.std(episode_means)),
        "asr": answered / max(total, 1),
        "network_fail_rate": network_fail / max(total, 1),
        "failover_rate": failover / max(total, 1),
        "mean_profit_cents": float(np.mean(profits)),
        "loss_making_share": loss_making / max(total, 1),
        "episode_means": episode_means,
        "n_samples": total,
    }
