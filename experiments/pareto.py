"""
Компроміс "маржинальність — якість обслуговування", Парето-фронт (п.3.7 плану).

Точки на площині (ASR, прибуток на виклик) на тих самих 30 ринках оцінки:
- LCR з порогом ASR при порогах 0.40..0.65 (крок 0.05);
- QBR з показником степеня: score = ASR^α / ціна, α = 0.5, 1, 2, 4;
- oracle з різним штрафом за збій мережі (0, 5, 10, 20, 40 ц) — привілейований орієнтир;
- IPPO, навчені з різним штрафом за збій (з аналізу чутливості, results/sensitivity/penalty_*.json)
  і основна модель.
Прибуток і ASR від ваг винагороди не залежать, тому всі точки порівнянні.
Точка належить Парето-фронту, якщо немає іншої з не меншими ASR і прибутком (і хоча б одним більшим).

Вихід: results/pareto.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from agents.baseline_lcr import N_FEATURES, MyopicOracleAgent, QualityFloorLCRAgent
from agents.reward import RewardWeights
from env.multi_agent_env import MultiDirectionRoutingEnv
from experiments.ippo_training import evaluate_detailed
from experiments.marl_common import EPISODE_LENGTH, N_CARRIERS, N_DIRECTIONS, RESULTS_DIR, SEED

FLOORS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
QBR_ALPHAS = (0.5, 1.0, 2.0, 4.0)
ORACLE_PENALTIES = (0, 5, 10, 20, 40)


def make_env(weights: RewardWeights | None = None) -> MultiDirectionRoutingEnv:
    return MultiDirectionRoutingEnv(N_DIRECTIONS, N_CARRIERS, EPISODE_LENGTH, seed=SEED,
                                    reward_weights=weights or RewardWeights())


def point(family: str, label: str, param: float, result: dict) -> dict:
    return {"family": family, "label": label, "param": param, "asr": result["asr"],
            "profit_cents": result["mean_profit_cents"], "network_fail_rate": result["network_fail_rate"],
            "reward": result["mean_step_reward"]}


def pareto_mask(points: list[dict]) -> list[bool]:
    out = []
    for p in points:
        dominated = any(q["asr"] >= p["asr"] and q["profit_cents"] >= p["profit_cents"]
                        and (q["asr"] > p["asr"] or q["profit_cents"] > p["profit_cents"]) for q in points)
        out.append(not dominated)
    return out


def main():
    points = []
    for f in FLOORS:
        env = make_env()
        pol = QualityFloorLCRAgent(env, asr_floor=f)
        points.append(point("LCR з порогом ASR", f"поріг {f:.2f}", f,
                            evaluate_detailed(env, lambda o: {a: pol.act(x) for a, x in o.items()})))
        print(f"  поріг {f:.2f}: ASR {points[-1]['asr']:.3f} прибуток {points[-1]['profit_cents']:.2f}", flush=True)

    for alpha in QBR_ALPHAS:
        env = make_env()

        def act(obs, alpha=alpha):
            out = {}
            for a, o in obs.items():
                m = o.reshape(N_CARRIERS, N_FEATURES)
                out[a] = int(np.argmax(m[:, 1] ** alpha / (m[:, 0] + 1e-3)))
            return out
        points.append(point("QBR", f"α={alpha:g}", alpha, evaluate_detailed(env, act)))
        print(f"  QBR α={alpha}: ASR {points[-1]['asr']:.3f} прибуток {points[-1]['profit_cents']:.2f}", flush=True)

    for pen in ORACLE_PENALTIES:
        env = make_env(replace(RewardWeights(), network_fail_penalty=float(pen)))
        oracles = {a: MyopicOracleAgent(env, a) for a in env.possible_agents}
        points.append(point("Oracle", f"штраф {pen} ц", pen,
                            evaluate_detailed(env, lambda o: {a: oracles[a].act(x) for a, x in o.items()})))
        print(f"  oracle штраф {pen}: ASR {points[-1]['asr']:.3f} прибуток {points[-1]['profit_cents']:.2f}", flush=True)

    main_eval = json.loads((RESULTS_DIR / "marl_final_eval.json").read_text(encoding="utf-8"))["ippo_stochastic"]
    points.append(point("IPPO", "основна модель (штраф 20 ц, 400 еп.)", 20, main_eval))
    for path in sorted((RESULTS_DIR / "sensitivity").glob("penalty_*.json")) + [RESULTS_DIR / "sensitivity" / "default.json"]:
        if path.exists():
            r = json.loads(path.read_text(encoding="utf-8"))
            pen = r["weights"]["network_fail_penalty"]
            points.append(point("IPPO", f"штраф {pen:g} ц (200 еп.)", pen, r["ippo"]))

    for p, on_front in zip(points, pareto_mask(points)):
        p["pareto"] = on_front
    # окремий фронт без привілейованого oracle: лише стратегії, доступні на практиці
    practical = [p for p in points if p["family"] != "Oracle"]
    for p, on_front in zip(practical, pareto_mask(practical)):
        p["pareto_practical"] = on_front
    (RESULTS_DIR / "pareto.json").write_text(json.dumps(points, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Парето-фронт:", [f"{p['family']} {p['label']}" for p in points if p["pareto"]])
    print("Без oracle:", [f"{p['family']} {p['label']}" for p in points if p.get("pareto_practical")])


if __name__ == "__main__":
    main()
