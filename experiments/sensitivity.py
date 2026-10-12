"""
Аналіз чутливості до ваг функції винагороди і гіперпараметрів IPPO (п.3.6 плану).

Кожна конфігурація: IPPO навчається з нуля 200 епізодів (ринки seeds 0..199, seed 42),
оцінка на тих самих 30 нових ринках (seeds 1000..1029), що й основний експеримент.
Для конфігурацій з іншими вагами винагороди LCR з порогом ASR і oracle
оцінюються за ТИМИ САМИМИ вагами, тож перевага IPPO порівнюється чесно.
Прибуток, ASR і частка збоїв від ваг не залежать — вони потрібні для Парето (п.3.7).

Запуск: python experiments/sensitivity.py [назва_конфігурації ...]  (без аргументів — усі)
Вихід: results/sensitivity/<назва>.json, зведення — results/sensitivity_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from agents.baseline_lcr import MyopicOracleAgent, QualityFloorLCRAgent
from agents.reward import RewardWeights
from env.multi_agent_env import MultiDirectionRoutingEnv
from experiments.ippo_training import evaluate_detailed, ippo_act_fn, train_ippo
from experiments.marl_common import EPISODE_LENGTH, N_CARRIERS, N_DIRECTIONS, RESULTS_DIR, SEED

N_EPISODES = 200
OUT_DIR = RESULTS_DIR / "sensitivity"
DEFAULT_W = RewardWeights()

# назва -> (параметр, значення, ваги винагороди, параметри IPPO)
CONFIGS: dict[str, tuple[str, float, RewardWeights, dict]] = {
    "default": ("базова", 0, DEFAULT_W, {}),
    **{f"penalty_{p}": ("штраф за збій, ц", p, replace(DEFAULT_W, network_fail_penalty=float(p)), {})
       for p in (0, 5, 10, 40)},
    **{f"pdd_{p}": ("штраф PDD, ц/с", p, replace(DEFAULT_W, pdd_penalty_weight=float(p)), {}) for p in (0, 3)},
    **{f"lr_{lr}": ("actor lr", lr, DEFAULT_W, {"actor_lr": lr}) for lr in (1.5e-4, 1.5e-3)},
    **{f"gamma_{g}": ("gamma", g, DEFAULT_W, {"gamma": g}) for g in (0.5, 0.99)},
    **{f"entropy_{e}": ("коеф. ентропії", e, DEFAULT_W, {"entropy_coef": e}) for e in (0.0, 0.05)},
    **{f"clip_{c}": ("PPO clip", c, DEFAULT_W, {"clip_eps": c}) for c in (0.1, 0.3)},
}


def make_env(weights: RewardWeights) -> MultiDirectionRoutingEnv:
    return MultiDirectionRoutingEnv(n_directions=N_DIRECTIONS, n_carriers=N_CARRIERS,
                                    episode_length=EPISODE_LENGTH, seed=SEED, reward_weights=weights)


def heuristic_eval(weights: RewardWeights, kind: str) -> dict:
    """LCR з порогом або oracle за заданими вагами (oracle змінює рішення разом із вагами)."""
    env = make_env(weights)
    if kind == "floor":
        policy = QualityFloorLCRAgent(env)
        return evaluate_detailed(env, lambda obs: {a: policy.act(o) for a, o in obs.items()})
    oracles = {a: MyopicOracleAgent(env, a) for a in env.possible_agents}
    return evaluate_detailed(env, lambda obs: {a: oracles[a].act(o) for a, o in obs.items()})


def run(name: str):
    param, value, weights, agent_kwargs = CONFIGS[name]
    print(f"[{name}] {param}={value}", flush=True)
    started = time.time()
    agent, curve = train_ippo(N_EPISODES, SEED, weights=weights, agent_kwargs=agent_kwargs, log_every=50)
    env = make_env(weights)
    result = {
        "name": name, "parameter": param, "value": value,
        "weights": asdict(weights), "agent_kwargs": agent_kwargs,
        "ippo": evaluate_detailed(env, ippo_act_fn(agent, env), extra_weights={"default": DEFAULT_W}),
        "train_curve": curve, "train_seconds": time.time() - started,
    }
    if weights != DEFAULT_W:
        result["lcr_asr_floor"] = heuristic_eval(weights, "floor")
        result["myopic_oracle"] = heuristic_eval(weights, "oracle")
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{name}] IPPO {result['ippo']['mean_step_reward']:.2f} ц/виклик ({time.time() - started:.0f}s)",
          flush=True)


def summarize():
    """Зведена таблиця з усіх наявних results/sensitivity/*.json."""
    rows = []
    default_floor = None
    base = RESULTS_DIR / "marl_baseline_reference.json"
    if base.exists():
        default_floor = json.loads(base.read_text(encoding="utf-8"))["lcr_asr_floor"]["mean_step_reward"]
    for name in CONFIGS:
        path = OUT_DIR / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        ippo = r["ippo"]
        floor = r["lcr_asr_floor"]["mean_step_reward"] if "lcr_asr_floor" in r else default_floor
        oracle = r["myopic_oracle"]["mean_step_reward"] if "myopic_oracle" in r else None
        rows.append({
            "name": name, "parameter": r["parameter"], "value": r["value"],
            "ippo_reward": ippo["mean_step_reward"],
            "ippo_reward_default_weights": ippo["reward_under"]["default"],
            "floor_reward": floor, "oracle_reward": oracle,
            "advantage_vs_floor": None if floor is None else ippo["mean_step_reward"] - floor,
            "profit_cents": ippo["mean_profit_cents"], "asr": ippo["asr"],
            "network_fail_rate": ippo["network_fail_rate"], "loss_making_share": ippo["loss_making_share"],
            "floor_profit_cents": r["lcr_asr_floor"]["mean_profit_cents"] if "lcr_asr_floor" in r else None,
            "floor_asr": r["lcr_asr_floor"]["asr"] if "lcr_asr_floor" in r else None,
        })
    (RESULTS_DIR / "sensitivity_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    for row in rows:
        adv = row["advantage_vs_floor"]
        print(f"  {row['name']:14s} IPPO {row['ippo_reward']:6.2f}  перевага над LCR з порогом "
              f"{'n/a' if adv is None else f'{adv:+.2f}'}  ASR {row['asr']:.3f}  прибуток {row['profit_cents']:.2f}")


if __name__ == "__main__":
    torch.set_num_threads(1)   # прогони конфігурацій паралельні між процесами, а не всередині
    names = sys.argv[1:] or list(CONFIGS)
    if names == ["summary"]:
        summarize()
    else:
        for n in names:
            run(n)
        summarize()
