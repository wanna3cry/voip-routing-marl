"""
Генерація великого синтетичного датасету викликів (call log) для розділу
"Підготовка даних" (п.1.6 плану). Не залежить від torch.

Гетерогенність трафіку: кожному напрямку призначається один з п'яти типів
джерела маршрутизації (LCR / LCR з порогом ASR / QBR / random / myopic oracle) — імітує клієнтів
з різним рівнем софістикованості власного routing.

Масштаб: 40 carriers, 50 напрямків, 400 кроків, 50 епізодів
-> 50 * 400 * 50 = 1,000,000 рядків call log.
Колонки відповідають CDR білінгової системи: тариф напрямку, ціна carrier,
маржа, прибуток виклику, NER/ASR/ACD/PDD, failover, результат виклику
(answered / no_answer / network_fail).
"""
from __future__ import annotations

import sys
import csv
import time
from pathlib import Path

# Дозволяє запускати скрипт звідки завгодно — без залежності від PYTHONPATH/venv.
sys.path.insert(0, str(Path(__file__).parent.parent))

from env.multi_agent_env import MultiDirectionRoutingEnv
from agents.baseline_lcr import (
    BaselineLCRAgent, MyopicOracleAgent, QualityBasedRoutingAgent, QualityFloorLCRAgent, RandomRoutingAgent,
)
from agents.reward import RewardWeights

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# --- Масштаб датасету (можна перевизначити аргументом: кількість епізодів) ---
N_CARRIERS = 40
N_DIRECTIONS = 50
EPISODE_LENGTH = 400
N_EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 50
SEED = 7
SOURCE_TYPES = ("baseline_lcr", "lcr_asr_floor", "qbr", "random", "myopic_oracle")

COLUMNS = [
    "episode", "step", "direction_id", "traffic_source_type",
    "requested_carrier_id", "carrier_id", "failover",
    "retail_eur_per_min", "price_eur_per_min", "margin_eur_per_min",
    "ner", "asr", "acd_sec", "pdd_ms", "outcome", "call_succeeded", "profit_cents", "reward",
]


def main():
    env = MultiDirectionRoutingEnv(
        n_directions=N_DIRECTIONS, n_carriers=N_CARRIERS, episode_length=EPISODE_LENGTH,
        seed=SEED, reward_weights=RewardWeights(),
    )

    # Тип джерела трафіку призначається напрямкам циклічно
    direction_source = {a: SOURCE_TYPES[i % len(SOURCE_TYPES)] for i, a in enumerate(env.possible_agents)}
    policies = {}
    for i, a in enumerate(env.possible_agents):
        source = direction_source[a]
        policies[a] = {
            "baseline_lcr": lambda: BaselineLCRAgent(env),
            "lcr_asr_floor": lambda: QualityFloorLCRAgent(env),
            "qbr": lambda: QualityBasedRoutingAgent(env),
            "random": lambda: RandomRoutingAgent(env, seed=SEED + i),
            "myopic_oracle": lambda: MyopicOracleAgent(env, agent_name=a),
        }[source]()

    call_log_path = RESULTS_DIR / "call_log.csv"
    expected_rows = N_EPISODES * EPISODE_LENGTH * N_DIRECTIONS
    print(f"Генерація: {N_CARRIERS} carriers, {N_DIRECTIONS} напрямків, {N_EPISODES} епізодів "
          f"x {EPISODE_LENGTH} кроків -> ~{expected_rows:,} рядків")

    t_start = time.time()
    n_rows = 0
    with open(call_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)

        for ep in range(N_EPISODES):
            observations, _ = env.reset(seed=1_000_000 + ep)
            for p in policies.values():
                p.reset()

            step, rows = 0, []
            while env.agents:
                actions = {a: policies[a].act(observations[a]) for a in env.agents}
                observations, rewards, _, _, infos = env.step(actions)
                for a, info in infos.items():
                    carrier = env.carrier_profiles[info["carrier_id"]]
                    rows.append([
                        ep, step, a, direction_source[a],
                        info["requested_carrier_id"], info["carrier_id"], int(info["failover"]),
                        round(info["retail_rate"], 5), round(carrier.base_price, 5),
                        round(info["margin_eur_per_min"], 5),
                        round(info["ner"], 4), round(info["asr"], 4), round(info["acd"], 2), round(info["pdd"], 1),
                        info["outcome"], int(info["call_succeeded"]),
                        round(info["profit_cents"], 4), round(rewards[a], 4),
                    ])
                step += 1

            writer.writerows(rows)
            n_rows += len(rows)
            if ep % 10 == 0 or ep == N_EPISODES - 1:
                print(f"  episode {ep:3d}/{N_EPISODES}: {n_rows:,} рядків ({time.time() - t_start:.0f}s)")

    size_mb = call_log_path.stat().st_size / (1024 * 1024)
    print(f"\nГотово: {n_rows:,} рядків, {size_mb:.1f} MB, за {time.time() - t_start:.0f}s")
    print(f"Датасет: {call_log_path}")


if __name__ == "__main__":
    main()
