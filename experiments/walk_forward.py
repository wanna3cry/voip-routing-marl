"""
Walk-forward оцінювання на ринку, що змінюється в часі (п.3.3 плану).

Основний протокол (нові ринки для оцінки) перевіряє узагальнення між ринками. Тут —
інша вісь: ОДИН ринок живе багато "днів", ціни carriers дрейфують, якість коливається,
окремі carriers отримують тимчасові провали якості з поступовим відновленням.
Протокол: для кожного дня k модель може використовувати лише дні 1..k (донавчання на
ринку дня k), а оцінюється на дні k+1, якого ще не бачила. Порівняння:
- IPPO без змін (заморожена основна модель);
- IPPO walk-forward (щодня донавчається кількома епізодами на вчорашньому ринку);
- LCR з порогом ASR; oracle (привілейований орієнтир).
Усе з фіксованими seeds: базові ринки 7000..7002, шум дня — seed 100*k + повтор.

Вихід: results/walk_forward.json
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from scipy import stats

from agents.baseline_lcr import MyopicOracleAgent, QualityFloorLCRAgent
from agents.ippo import IPPOAgent, RolloutBuffer
from env.multi_agent_env import Market, MultiDirectionRoutingEnv
from experiments.ippo_training import ippo_act_fn, obs_batch
from experiments.marl_common import EPISODE_LENGTH, N_CARRIERS, N_DIRECTIONS, RESULTS_DIR

BASE_MARKETS = (7000, 7001, 7002)
N_DAYS = 15
EVAL_REPEATS = 2
FINETUNE_EPISODES = 4


def base_market(seed: int) -> Market:
    env = MultiDirectionRoutingEnv(N_DIRECTIONS, N_CARRIERS, EPISODE_LENGTH, seed=seed)
    env.reset(seed=seed)
    return Market(list(env.carrier_profiles), [env.retail_rates[a] for a in env.possible_agents],
                  [env.answer_rates[a] for a in env.possible_agents])


def next_day(market: Market, original: Market, rng: np.random.Generator) -> Market:
    """Один день: дрейф цін, коливання якості з поверненням до норми, випадкові провали якості."""
    profiles = []
    for p, p0 in zip(market.carrier_profiles, original.carrier_profiles):
        ner = p.base_ner + 0.3 * (p0.base_ner - p.base_ner) + rng.normal(0, 0.01)
        if rng.random() < 0.06:                       # провал якості carrier (аварія, перевантаження у партнера)
            ner -= rng.uniform(0.1, 0.25)
        profiles.append(replace(
            p,
            base_price=float(np.clip(p.base_price * np.exp(rng.normal(0, 0.04)), 0.005, 0.15)),
            base_ner=float(np.clip(ner, 0.4, 0.99)),
            base_pdd=float(np.clip(p.base_pdd + 0.3 * (p0.base_pdd - p.base_pdd) + rng.normal(0, 80), 300, 6000)),
        ))
    answer = [float(np.clip(a + rng.normal(0, 0.01), 0.5, 0.8)) for a in market.answer_rates]
    return Market(profiles, list(market.retail_rates), answer)


def evaluate(env, act_fn, market: Market, day: int, on_reset=None) -> float:
    rewards = []
    for r in range(EVAL_REPEATS):
        observations, _ = env.reset(seed=100 * day + r, options={"market": market})
        if on_reset:
            on_reset()
        while env.agents:
            observations, step_rewards, _, _, _ = env.step(act_fn(observations))
            rewards.extend(step_rewards.values())
    return float(np.mean(rewards))


def finetune(agent: IPPOAgent, env, market: Market, day: int):
    """Донавчання на ринку минулого дня (лише минулі дані)."""
    index = {a: i for i, a in enumerate(env.possible_agents)}
    buffer = RolloutBuffer()
    for e in range(FINETUNE_EPISODES):
        observations, _ = env.reset(seed=10_000 + 100 * day + e, options={"market": market})
        agents = list(env.possible_agents)
        while env.agents:
            obs = obs_batch(observations, agents, index, N_DIRECTIONS)
            actions, log_probs, values = agent.act_batch(obs)
            observations, rewards, _, _, _ = env.step({a: int(x) for a, x in zip(agents, actions)})
            buffer.add_step(obs, actions, log_probs, values, [rewards[a] for a in agents], np.zeros(len(agents)))
        agent.update(buffer, agent.value_batch(obs_batch(observations, agents, index, N_DIRECTIONS)))
        buffer.clear()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = RESULTS_DIR / "marl_final_agent.pt"
    rows = []
    for base_seed in BASE_MARKETS:
        rng = np.random.default_rng(base_seed)
        original = market = base_market(base_seed)
        frozen = IPPOAgent.from_checkpoint(model)
        adaptive = IPPOAgent.from_checkpoint(model)
        for opt in (adaptive.actor_opt, adaptive.critic_opt):
            for g in opt.param_groups:
                g["lr"] *= 0.3
        env = MultiDirectionRoutingEnv(N_DIRECTIONS, N_CARRIERS, EPISODE_LENGTH, seed=base_seed)
        env.reset(seed=base_seed)
        floor = QualityFloorLCRAgent(env)
        oracles = {a: MyopicOracleAgent(env, a) for a in env.possible_agents}
        started = time.time()
        for day in range(1, N_DAYS + 1):
            finetune(adaptive, env, market, day)              # навчання лише на дні k
            market = next_day(market, original, rng)          # оцінка на дні k+1
            row = {
                "base_market": base_seed, "day": day + 1,
                "ippo_frozen": evaluate(env, ippo_act_fn(frozen, env), market, day),
                "ippo_walk_forward": evaluate(env, ippo_act_fn(adaptive, env), market, day),
                "lcr_asr_floor": evaluate(env, lambda o: {a: floor.act(x) for a, x in o.items()}, market, day),
                "myopic_oracle": evaluate(env, lambda o: {a: oracles[a].act(x) for a, x in o.items()}, market, day),
                "mean_ner": float(np.mean([p.base_ner for p in market.carrier_profiles])),
            }
            rows.append(row)
            print(f"  ринок {base_seed} день {day + 1:2d}: IPPO {row['ippo_frozen']:5.2f}  "
                  f"IPPO-WF {row['ippo_walk_forward']:5.2f}  LCR-поріг {row['lcr_asr_floor']:5.2f}  "
                  f"oracle {row['myopic_oracle']:5.2f}  ({time.time() - started:.0f}s)", flush=True)

    def paired(a, b):
        x, y = np.array([r[a] for r in rows]), np.array([r[b] for r in rows])
        d = x - y
        t = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return {"mean_diff": float(d.mean()), "ci95": [float(d.mean() - t), float(d.mean() + t)],
                "wilcoxon_p": float(stats.wilcoxon(x, y).pvalue), "wins": int((d > 0).sum()), "n": len(d)}

    summary = {k: float(np.mean([r[k] for r in rows]))
               for k in ("ippo_frozen", "ippo_walk_forward", "lcr_asr_floor", "myopic_oracle")}
    out = {"rows": rows, "summary": summary, "paired": {
        "ippo_walk_forward_vs_ippo_frozen": paired("ippo_walk_forward", "ippo_frozen"),
        "ippo_frozen_vs_lcr_asr_floor": paired("ippo_frozen", "lcr_asr_floor"),
        "ippo_walk_forward_vs_lcr_asr_floor": paired("ippo_walk_forward", "lcr_asr_floor"),
    }}
    for k, v in out["paired"].items():
        print(f"    {k:36s} Δ={v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}] p={v['wilcoxon_p']:.1e}")
    (RESULTS_DIR / "walk_forward.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
