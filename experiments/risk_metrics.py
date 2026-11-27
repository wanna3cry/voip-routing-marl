# Ризик стратегій: VaR, CVaR і ймовірність збиткового ринку та дня
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from scipy import stats

from agents.baseline_lcr import BaselineLCRAgent, QualityBasedRoutingAgent, RandomRoutingAgent
from env.multi_agent_env import MultiDirectionRoutingEnv
from experiments.marl_common import EPISODE_LENGTH, N_CARRIERS, N_DIRECTIONS, RESULTS_DIR, SEED, make_env
from experiments.marl_extensions import N_EPISODES, train_bandits, train_idqn
from experiments.walk_forward import BASE_MARKETS, N_DAYS, base_market, evaluate, next_day

ALPHAS = (0.05, 0.10)
STRATEGIES = ["random", "baseline_lcr", "qbr", "lcr_asr_floor", "independent_bandits", "idqn",
              "ippo_stochastic", "myopic_oracle"]


def risk(x) -> dict:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    losses = int((x < 0).sum())
    out = {"n": n, "mean": float(x.mean()), "std": float(x.std(ddof=1)), "min": float(x[0]),
           "p_loss": losses / n,
           # верхня межа 95% ДІ Клоппера-Пірсона для ймовірності збитку
           "p_loss_upper95": float(stats.beta.ppf(0.95, losses + 1, n - losses)) if losses < n else 1.0}
    for a in ALPHAS:
        k = max(1, int(np.ceil(a * n)))
        out[f"var_{int(a * 100)}"] = float(np.quantile(x, a))        # квантиль результату рівня a
        out[f"cvar_{int(a * 100)}"] = float(x[:k].mean())             # середнє серед a найгірших
    return out


def by_market() -> dict:
    files = ["marl_baseline_reference.json", "marl_final_eval.json", "marl_extensions.json"]
    data = {}
    for f in files:
        data.update(json.loads((RESULTS_DIR / f).read_text(encoding="utf-8")))
    return {s: risk(data[s]["episode_means"]) for s in STRATEGIES}


def by_day() -> tuple[dict, list]:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    # навчені на тих самих ринках, що й у marl_extensions
    train_env = make_env()
    idqn, _ = train_idqn(train_env, N_EPISODES, SEED)
    bandit, _ = train_bandits(train_env, N_EPISODES, SEED)
    wf = {(r["base_market"], r["day"]): r
          for r in json.loads((RESULTS_DIR / "walk_forward.json").read_text(encoding="utf-8"))["rows"]}
    rows = []
    for base_seed in BASE_MARKETS:
        rng = np.random.default_rng(base_seed)
        original = market = base_market(base_seed)
        env = MultiDirectionRoutingEnv(N_DIRECTIONS, N_CARRIERS, EPISODE_LENGTH, seed=base_seed)
        env.reset(seed=base_seed)
        policies = {
            "random": {a: RandomRoutingAgent(env, seed=i) for i, a in enumerate(env.possible_agents)},
            "baseline_lcr": {a: BaselineLCRAgent(env) for a in env.possible_agents},
            "qbr": {a: QualityBasedRoutingAgent(env) for a in env.possible_agents},
        }
        for day in range(1, N_DAYS + 1):
            market = next_day(market, original, rng)       # та сама послідовність днів, що й у walk_forward
            row = dict(wf[(base_seed, day + 1)])
            for name, pol in policies.items():
                row[name] = evaluate(env, lambda o, pol=pol: {a: pol[a].act(x) for a, x in o.items()}, market, day)
            row["idqn"] = evaluate(env, lambda o: {a: idqn.act(x, training=False) for a, x in o.items()}, market, day)
            row["independent_bandits"] = evaluate(
                env, lambda o: {a: bandit.act(x, training=False) for a, x in o.items()}, market, day)
            rows.append(row)
            print(f"  ринок {base_seed} день {day + 1:2d}: " +
                  "  ".join(f"{k} {row[k]:5.2f}" for k in ("random", "baseline_lcr", "qbr", "idqn",
                                                          "independent_bandits")), flush=True)
    names = ["random", "baseline_lcr", "qbr", "lcr_asr_floor", "independent_bandits", "idqn",
             "ippo_frozen", "ippo_walk_forward", "myopic_oracle"]
    return {s: risk([r[s] for r in rows]) for s in names}, rows


def main():
    started = time.time()
    out = {"alphas": ALPHAS, "by_market": by_market()}
    out["by_day"], out["day_rows"] = by_day()
    for level in ("by_market", "by_day"):
        print(level)
        for s, r in out[level].items():
            print(f"  {s:20s} сер {r['mean']:5.2f}  VaR5 {r['var_5']:5.2f}  CVaR5 {r['cvar_5']:5.2f}  "
                  f"VaR10 {r['var_10']:5.2f}  CVaR10 {r['cvar_10']:5.2f}  P(збиток) {r['p_loss']:.3f}")
    (RESULTS_DIR / "risk_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"готово за {time.time() - started:.0f} с")


if __name__ == "__main__":
    main()
