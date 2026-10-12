"""
Навчання IPPO на MultiDirectionRoutingEnv (25 carriers, 30 напрямків).

Протокол:
- навчання на ринках seeds 0..N-1 (кожен епізод — новий пул carriers і тарифи);
- кожні EVAL_EVERY епізодів — контрольна оцінка на фіксованих ринках
  (seeds 500..502), щоб крива навчання не тонула в шумі "легкий/важкий ринок";
- фінальна оцінка на 30 нових ринках (seeds 1000..1029) — тих самих, що й у
  marl_baseline_reference.py, у двох режимах: stochastic (політика як є,
  змішана стратегія розподіляє трафік) і greedy (argmax).

Виводить:
- results/marl_training_curve.json — per-episode метрики навчання + контрольна оцінка
- results/marl_final_agent.pt — ваги actor/critic
- results/marl_final_eval.json — фінальна оцінка IPPO (stochastic і greedy)

Запуск: python experiments/train_marl.py [кількість_епізодів] [seed]
(seed, відмінний від 42, додає суфікс _seed<N> до файлів результатів — для перевірки стійкості)
"""
from __future__ import annotations

import sys
import json
import time
from pathlib import Path

# Дозволяє запускати скрипт звідки завгодно — без залежності від PYTHONPATH/venv.
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from agents.ippo import IPPOAgent, RolloutBuffer, make_agent_obs
from experiments.marl_common import (
    N_CARRIERS, N_DIRECTIONS, EPISODE_LENGTH, SEED, RESULTS_DIR,
    make_env, evaluate_policy,
)

N_TRAINING_EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 400
TRAIN_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else SEED
SUFFIX = "" if TRAIN_SEED == SEED else f"_seed{TRAIN_SEED}"
EVAL_EVERY = 20
CHECKPOINT_SEED_OFFSET = 500   # контрольні ринки для кривої навчання (не перетинаються з фінальними)
N_CHECKPOINT_EPISODES = 3


def build_obs_batch(observations: dict, agents: list[str], index: dict[str, int]) -> np.ndarray:
    """Спостереження всіх агентів + one-hot ідентифікатор -> (n_agents, obs_dim)."""
    return np.stack([make_agent_obs(observations[a], index[a], N_DIRECTIONS) for a in agents])


def make_act_fn(agent: IPPOAgent, index: dict[str, int], deterministic: bool):
    """Обгортка IPPO під інтерфейс evaluate_policy: observations -> actions."""
    def act_fn(observations: dict) -> dict:
        agents = list(observations.keys())
        obs = build_obs_batch(observations, agents, index)
        if deterministic:
            acts = agent.act_batch_deterministic(obs)
        else:
            acts, _, _ = agent.act_batch(obs)
        return {a: int(x) for a, x in zip(agents, acts)}
    return act_fn


def main():
    env = make_env()
    index = {name: i for i, name in enumerate(env.possible_agents)}
    agent = IPPOAgent(n_carriers=N_CARRIERS, n_agents=N_DIRECTIONS, seed=TRAIN_SEED)
    buffer = RolloutBuffer()
    curve = []

    print(f"IPPO: {N_CARRIERS} carriers, {N_DIRECTIONS} напрямків, {N_TRAINING_EPISODES} епізодів, seed={TRAIN_SEED}")
    t_start = time.time()

    for ep in range(N_TRAINING_EPISODES):
        observations, _ = env.reset(seed=ep + (0 if TRAIN_SEED == SEED else 10_000 * TRAIN_SEED))
        agents = list(env.possible_agents)
        ep_rewards, ep_net_fail, ep_failover = [], 0, 0

        while env.agents:
            obs = build_obs_batch(observations, agents, index)
            actions, log_probs, values = agent.act_batch(obs)
            observations, rewards, _, _, infos = env.step({a: int(x) for a, x in zip(agents, actions)})

            step_rewards = np.array([rewards[a] for a in agents], dtype=np.float32)
            # Обрізання за часом (truncation) — не термінальний стан: done=0, bootstrap з V(s_T)
            buffer.add_step(obs, actions, log_probs, values, step_rewards, np.zeros(len(agents)))
            ep_rewards.extend(step_rewards.tolist())
            ep_net_fail += sum(infos[a]["network_fail"] for a in agents)
            ep_failover += sum(infos[a]["failover"] for a in agents)

        last_values = agent.value_batch(build_obs_batch(observations, agents, index))
        stats = agent.update(buffer, last_values)
        buffer.clear()

        n_calls = len(ep_rewards)
        record = {
            "episode": ep,
            "mean_reward": float(np.mean(ep_rewards)),
            "network_fail_rate": ep_net_fail / n_calls,
            "failover_rate": ep_failover / n_calls,
            **stats,
        }

        if ep % EVAL_EVERY == 0 or ep == N_TRAINING_EPISODES - 1:
            check = evaluate_policy(
                env, make_act_fn(agent, index, deterministic=False),
                n_episodes=N_CHECKPOINT_EPISODES, seed_offset=CHECKPOINT_SEED_OFFSET,
            )
            record["checkpoint_reward"] = check["mean_step_reward"]
            record["checkpoint_asr"] = check["asr"]
            print(f"  ep={ep:4d}  train_reward={record['mean_reward']:6.2f}  "
                  f"checkpoint_reward={check['mean_step_reward']:6.2f}  "
                  f"ASR={check['asr']:.3f}  entropy={stats['entropy']:.3f}  "
                  f"kl={stats['approx_kl']:.4f}  ({time.time() - t_start:.0f}s)", flush=True)

        curve.append(record)

    with open(RESULTS_DIR / f"marl_training_curve{SUFFIX}.json", "w", encoding="utf-8") as f:
        json.dump(curve, f, indent=2)
    torch.save({**agent.state_dict(), "n_carriers": N_CARRIERS, "n_directions": N_DIRECTIONS},
               RESULTS_DIR / f"marl_final_agent{SUFFIX}.pt")
    print(f"\nНавчання завершено за {time.time() - t_start:.0f}s")

    # --- Фінальна оцінка на 30 нових ринках (ті самі seeds, що й у baseline) ---
    final = {}
    for mode, deterministic in (("ippo_stochastic", False), ("ippo_greedy", True)):
        result = evaluate_policy(env, make_act_fn(agent, index, deterministic))
        final[mode] = result
        print(f"  {mode:16s} reward/виклик={result['mean_step_reward']:6.2f} ц  "
              f"ASR={result['asr']:.3f}  збої мережі={result['network_fail_rate']:.3f}  "
              f"failover={result['failover_rate']:.3f}")

    with open(RESULTS_DIR / f"marl_final_eval{SUFFIX}.json", "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(f"Фінальна оцінка: {RESULTS_DIR / f'marl_final_eval{SUFFIX}.json'}")


if __name__ == "__main__":
    main()
