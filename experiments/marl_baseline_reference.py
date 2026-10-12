"""
Евристичні стратегії під тією самою конкуренцією за capacity, що й IPPO
(25 carriers, 30 напрямків, спільний пул) — на тих самих 30 ринках
(seeds 1000..1029), що й фінальна оцінка в train_marl.py.

Стратегії: random, LCR, LCR з порогом ASR 55%, QBR, myopic oracle
(жадібний за очікуваним прибутком, з привілейованим знанням формули винагороди і тарифів).

Не залежить від torch. Вивід: results/marl_baseline_reference.json
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.baseline_lcr import (
    BaselineLCRAgent, MyopicOracleAgent, QualityBasedRoutingAgent, QualityFloorLCRAgent, RandomRoutingAgent,
)
from experiments.marl_common import RESULTS_DIR, make_env, evaluate_policy


def build_policies(env, name: str) -> dict:
    """Окремий екземпляр політики на кожен напрямок (oracle потребує тариф свого напрямку)."""
    factories = {
        "random": lambda i, a: RandomRoutingAgent(env, seed=i),
        "baseline_lcr": lambda i, a: BaselineLCRAgent(env),
        "lcr_asr_floor": lambda i, a: QualityFloorLCRAgent(env),
        "qbr": lambda i, a: QualityBasedRoutingAgent(env),
        "myopic_oracle": lambda i, a: MyopicOracleAgent(env, agent_name=a),
    }
    return {a: factories[name](i, a) for i, a in enumerate(env.possible_agents)}


def main():
    env = make_env()
    results = {}
    for name in ("random", "baseline_lcr", "lcr_asr_floor", "qbr", "myopic_oracle"):
        policies = build_policies(env, name)

        def act_fn(observations, policies=policies):
            return {a: policies[a].act(obs) for a, obs in observations.items()}

        def on_reset(policies=policies):
            for p in policies.values():
                p.reset()

        result = evaluate_policy(env, act_fn, on_reset)
        results[name] = result
        print(f"  {name:14s} reward/виклик={result['mean_step_reward']:6.2f} ц  "
              f"ASR={result['asr']:.3f}  збої мережі={result['network_fail_rate']:.3f}  "
              f"failover={result['failover_rate']:.3f}")

    with open(RESULTS_DIR / "marl_baseline_reference.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Збережено: {RESULTS_DIR / 'marl_baseline_reference.json'}")


if __name__ == "__main__":
    main()
