"""
Мультиагентні розширення алгоритмів з п.1.8 (п.1.9 плану): ті самі 30 напрямків і 25 carriers,
що й для IPPO, ті самі ринки навчання (seeds 0..N-1) і оцінки (seeds 1000..1029).

- Independent DQN (IDQN) з parameter sharing: одна еквіваріантна Q-мережа на всі напрямки,
  спільний replay buffer з переходами всіх агентів (кожен агент вважає інших частиною середовища);
- незалежні контекстні бандити з parameter sharing: спільна лінійна модель винагороди.
IPPO (experiments/train_marl.py) — третій, основний мультиагентний алгоритм.

Вихід: results/marl_extensions.json (+ парні порівняння з IPPO і LCR з порогом ASR)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from scipy import stats

from agents.contextual_bandit import ContextualBanditAgent
from agents.dqn import DQNAgent
from experiments.marl_common import N_CARRIERS, RESULTS_DIR, SEED, evaluate_policy, make_env

N_EPISODES = 200


def train_idqn(env, n_episodes: int, seed: int) -> tuple[DQNAgent, list[float]]:
    obs_dim = N_CARRIERS * 5
    agent = DQNAgent(obs_dim=obs_dim, n_actions=N_CARRIERS, seed=seed, architecture="equivariant",
                     discount_factor=0.9, buffer_capacity=100_000, batch_size=128, target_update_freq=200,
                     epsilon_decay=0.98)
    rng = np.random.default_rng(seed)
    curve = []
    for ep in range(n_episodes):
        observations, _ = env.reset(seed=ep)
        agents = list(env.possible_agents)
        rewards_ep = []
        while env.agents:
            batch = np.stack([observations[a] for a in agents])
            with torch.no_grad():
                greedy = agent.q_net(torch.as_tensor(batch, dtype=torch.float32)).argmax(dim=1).numpy()
            explore = rng.random(len(agents)) < agent.epsilon
            actions = np.where(explore, rng.integers(0, N_CARRIERS, len(agents)), greedy)
            next_obs, rewards, _, truncs, infos = env.step({a: int(x) for a, x in zip(agents, actions)})
            for a, x in zip(agents, actions):
                # зберігаємо фактично використаний carrier (після failover)
                agent.store_transition(observations[a], infos[a]["carrier_id"], rewards[a], next_obs[a],
                                       float(truncs[a]))
            agent.update()     # одне оновлення на крок середовища (30 нових переходів)
            observations = next_obs
            rewards_ep.extend(rewards.values())
        agent.decay_epsilon()
        curve.append(float(np.mean(rewards_ep)))
        if ep % 50 == 0 or ep == n_episodes - 1:
            print(f"    IDQN ep={ep:4d} reward={curve[-1]:6.2f} eps={agent.epsilon:.3f}", flush=True)
    return agent, curve


def train_bandits(env, n_episodes: int, seed: int) -> tuple[ContextualBanditAgent, list[float]]:
    agent = ContextualBanditAgent(n_carriers=N_CARRIERS, seed=seed, learning_rate=0.01, epsilon_decay=0.98)
    rng = np.random.default_rng(seed)
    curve = []
    for ep in range(n_episodes):
        observations, _ = env.reset(seed=ep)
        agents = list(env.possible_agents)
        rewards_ep = []
        while env.agents:
            actions = {a: (int(rng.integers(0, N_CARRIERS)) if rng.random() < agent.epsilon
                           else agent.act(observations[a], training=False)) for a in agents}
            next_obs, rewards, _, _, infos = env.step(actions)
            for a in agents:
                agent.update(observations[a], infos[a]["carrier_id"], rewards[a])
            observations = next_obs
            rewards_ep.extend(rewards.values())
        agent.decay_epsilon()
        curve.append(float(np.mean(rewards_ep)))
        if ep % 50 == 0 or ep == n_episodes - 1:
            print(f"    бандити ep={ep:4d} reward={curve[-1]:6.2f} eps={agent.epsilon:.3f}", flush=True)
    return agent, curve


def paired(a, b) -> dict:
    d = np.asarray(a) - np.asarray(b)
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    return {"mean_diff": float(d.mean()), "ci95": [float(d.mean() - t * se), float(d.mean() + t * se)],
            "wilcoxon_p": float(stats.wilcoxon(a, b).pvalue), "wins": int((d > 0).sum())}


def main():
    torch.set_num_threads(1)
    env = make_env()
    out = {}

    started = time.time()
    dqn, dqn_curve = train_idqn(env, N_EPISODES, SEED)
    out["idqn"] = evaluate_policy(env, lambda obs: {a: dqn.act(o, training=False) for a, o in obs.items()})
    out["idqn"]["train_curve"], out["idqn"]["train_seconds"] = dqn_curve, time.time() - started

    started = time.time()
    bandit, bandit_curve = train_bandits(env, N_EPISODES, SEED)
    out["independent_bandits"] = evaluate_policy(env, lambda obs: {a: bandit.act(o, training=False)
                                                                   for a, o in obs.items()})
    out["independent_bandits"]["train_curve"] = bandit_curve
    out["independent_bandits"]["train_seconds"] = time.time() - started

    ippo = json.loads((RESULTS_DIR / "marl_final_eval.json").read_text(encoding="utf-8"))["ippo_stochastic"]
    floor = json.loads((RESULTS_DIR / "marl_baseline_reference.json").read_text(encoding="utf-8"))["lcr_asr_floor"]
    out["_paired"] = {}
    for name in ("idqn", "independent_bandits"):
        r = out[name]
        out["_paired"][f"ippo_vs_{name}"] = paired(ippo["episode_means"], r["episode_means"])
        out["_paired"][f"{name}_vs_lcr_asr_floor"] = paired(r["episode_means"], floor["episode_means"])
        print(f"  {name:20s} {r['mean_step_reward']:6.2f} ц/виклик  ASR {r['asr']:.3f}  "
              f"збої {r['network_fail_rate']:.3f}  failover {r['failover_rate']:.3f}")
    for k, v in out["_paired"].items():
        print(f"    {k:34s} Δ={v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}] p={v['wilcoxon_p']:.1e}")
    (RESULTS_DIR / "marl_extensions.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
