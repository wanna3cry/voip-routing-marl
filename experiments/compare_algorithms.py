# Порівняння алгоритмів на задачі з одним напрямком
from __future__ import annotations

import sys
import time
import json
from pathlib import Path

# Щоб скрипт запускався з будь-якої папки
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from env.routing_env import VoipRoutingEnv
from agents.baseline_lcr import (
    BaselineLCRAgent, MyopicOracleAgent, QualityBasedRoutingAgent, QualityFloorLCRAgent, RandomRoutingAgent,
)
from agents.q_learning import QLearningAgent
from agents.contextual_bandit import ContextualBanditAgent
from agents.dqn import DQNAgent
from agents.reward import RewardWeights

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# Оцінює агента на n_episodes епізодах, повертає агреговані метрики
def evaluate_agent(agent, env: VoipRoutingEnv, n_episodes: int, agent_name: str) -> dict:
    episode_rewards = []
    profits = []
    answered = network_fail = loss_making = total_calls = 0
    decision_times = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=1000 + ep)  # нові ринки, однакові для всіх алгоритмів
        if hasattr(agent, "reset"):
            agent.reset()

        ep_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            t0 = time.perf_counter()
            if agent_name in ("q_learning", "contextual_bandit", "dqn", "dqn_equivariant"):
                action = agent.act(obs, training=False)
            else:
                action = agent.act(obs)
            decision_times.append(time.perf_counter() - t0)

            obs, reward, terminated, truncated, step_info = env.step(action)
            ep_reward += reward
            profits.append(step_info["profit_cents"])
            total_calls += 1
            answered += step_info["call_succeeded"]
            network_fail += step_info["network_fail"]
            loss_making += step_info["margin_eur_per_min"] < 0

        episode_rewards.append(ep_reward / env.episode_length)

    return {
        "agent": agent_name,
        "mean_step_reward": float(np.mean(episode_rewards)),       # євроценти на виклик
        "std_episode_mean": float(np.std(episode_rewards)),
        "mean_profit_cents": float(np.mean(profits)),
        "asr": answered / max(total_calls, 1),
        "network_fail_rate": network_fail / max(total_calls, 1),
        "loss_making_share": loss_making / max(total_calls, 1),
        "mean_decision_time_ms": float(np.mean(decision_times)) * 1000,
        "episode_means": [float(x) for x in episode_rewards],
    }


# Навчає Q-learning агента на n_episodes епізодах
def train_q_learning(env: VoipRoutingEnv, n_episodes: int = 500, seed: int = 42) -> QLearningAgent:
    agent = QLearningAgent(n_carriers=env.n_carriers, seed=seed)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)  # різні seeds для навчання (різноманітність досвіду)
        terminated = truncated = False

        while not (terminated or truncated):
            action = agent.act(obs, training=True)
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated or truncated)
            obs = next_obs

        agent.decay_epsilon()

    return agent


# Навчає лінійний контекстний бандит
def train_contextual_bandit(
    env: VoipRoutingEnv, n_episodes: int = 500, seed: int = 42
) -> ContextualBanditAgent:
    agent = ContextualBanditAgent(n_carriers=env.n_carriers, seed=seed)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        terminated = truncated = False

        while not (terminated or truncated):
            action = agent.act(obs, training=True)
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            agent.update(obs, action, reward)
            obs = next_obs

        agent.decay_epsilon()

    return agent


# Навчає DQN агента на n_episodes епізодах
def train_dqn(
    env: VoipRoutingEnv, n_episodes: int = 300, seed: int = 42, architecture: str = "mlp"
) -> tuple[DQNAgent, list[float]]:
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim=obs_dim, n_actions=env.n_carriers, seed=seed, architecture=architecture)
    loss_history = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        terminated = truncated = False

        while not (terminated or truncated):
            action = agent.act(obs, training=True)
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
            loss = agent.update()
            if loss is not None:
                loss_history.append(loss)
            obs = next_obs

        agent.decay_epsilon()

    return agent, loss_history


def main():
    N_CARRIERS = 15
    EPISODE_LENGTH = 200
    N_EVAL_EPISODES = 30  # з повторами для перевірки статистичної значущості

    weights = RewardWeights()
    env = VoipRoutingEnv(n_carriers=N_CARRIERS, episode_length=EPISODE_LENGTH, seed=0, reward_weights=weights)

    results = []

    print("Навчання Q-learning агента...")
    q_agent = train_q_learning(env, n_episodes=500, seed=42)

    print("Навчання contextual bandit агента...")
    bandit_agent = train_contextual_bandit(env, n_episodes=500, seed=42)

    print("Навчання DQN агента (плоский MLP)...")
    dqn_agent, dqn_loss_history = train_dqn(env, n_episodes=300, seed=42)

    print("Навчання DQN агента (перестановочно-еквіваріантна Q-мережа)...")
    dqn_eq_agent, _ = train_dqn(env, n_episodes=300, seed=42, architecture="equivariant")

    agents = {
        "random": RandomRoutingAgent(env, seed=0),
        "baseline_lcr": BaselineLCRAgent(env),
        "lcr_asr_floor": QualityFloorLCRAgent(env),
        "qbr": QualityBasedRoutingAgent(env),
        "q_learning": q_agent,
        "contextual_bandit": bandit_agent,
        "dqn": dqn_agent,
        "dqn_equivariant": dqn_eq_agent,
        "myopic_oracle": MyopicOracleAgent(env),
    }

    for name, agent in agents.items():
        result = evaluate_agent(agent, env, N_EVAL_EPISODES, name)
        results.append(result)
        print(f"  {name:18s} reward/виклик={result['mean_step_reward']:6.2f} ц  "
              f"прибуток={result['mean_profit_cents']:5.2f} ц  ASR={result['asr']:.3f}  "
              f"збої мережі={result['network_fail_rate']:.3f}  збиткові={result['loss_making_share']:.3f}")

    output_path = RESULTS_DIR / "comparison_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Зберігаємо криву збіжності DQN окремо (для графіків)
    loss_path = RESULTS_DIR / "dqn_loss_history.json"
    with open(loss_path, "w", encoding="utf-8") as f:
        json.dump(dqn_loss_history, f)

    print(f"\nРезультати збережено: {output_path}")
    print(f"Крива loss DQN збережена: {loss_path}")


if __name__ == "__main__":
    main()
