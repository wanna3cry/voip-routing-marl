"""
Статистична значущість різниць (п.3.4-3.5 плану).

Усі політики оцінені на тих самих 30 ринках (seeds 1000..1029), тому порівняння
ПАРНЕ: для кожного ринку різниця середньої винагороди IPPO і baseline.
Звітуємо середню різницю, 95% довірчий інтервал (t-розподіл), парний t-test
і Wilcoxon signed-rank test (непараметричний, без припущення нормальності).

Вхід: results/marl_baseline_reference.json, results/marl_final_eval.json
Вихід: results/marl_stats.json
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy import stats

RESULTS_DIR = Path(__file__).parent.parent / "results"


def paired_comparison(a: list[float], b: list[float]) -> dict:
    """Парне порівняння a - b по ринках: середня різниця, 95% ДІ, p-values."""
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    mean, sem = float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, n - 1))
    return {
        "mean_diff_cents": mean,
        "ci95": [mean - t_crit * sem, mean + t_crit * sem],
        "relative_diff": float(np.mean(a) / np.mean(b) - 1) if np.mean(b) != 0 else None,
        "ttest_p": float(stats.ttest_rel(a, b).pvalue),
        "wilcoxon_p": float(stats.wilcoxon(a, b).pvalue),
        "wins": int((diff > 0).sum()),
        "ties": int((np.abs(diff) < 1e-12).sum()),
        "n_markets": n,
    }


def main():
    with open(RESULTS_DIR / "marl_baseline_reference.json", encoding="utf-8") as f:
        baselines = json.load(f)
    with open(RESULTS_DIR / "marl_final_eval.json", encoding="utf-8") as f:
        ippo = json.load(f)

    reference = ippo["ippo_stochastic"]["episode_means"]
    results = {}
    for name, metrics in {**baselines, "ippo_greedy": ippo["ippo_greedy"]}.items():
        res = paired_comparison(reference, metrics["episode_means"])
        results[f"ippo_stochastic_vs_{name}"] = res
        lo, hi = res["ci95"]
        print(f"  IPPO vs {name:14s} Δ={res['mean_diff_cents']:+6.2f} ц  95% ДІ [{lo:+.2f}; {hi:+.2f}]  "
              f"Wilcoxon p={res['wilcoxon_p']:.2e}  краще/нічия/гірше {res['wins']}/{res['ties']}/{res['n_markets'] - res['wins'] - res['ties']}")

    with open(RESULTS_DIR / "marl_stats.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Збережено: {RESULTS_DIR / 'marl_stats.json'}")


if __name__ == "__main__":
    main()
