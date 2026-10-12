"""
Оцінка пропускної здатності прототипу (п.4.7 плану).

Вимірюється на машині запуску (результат залежить від CPU):
1. онлайн-селектор: пакет рішень для 30 напрямків (один forward pass) — затримка p50/p95/p99
   і рішень/с; окремо пакети 1, 30, 300, 1000 спостережень (масштабування з кількістю викликів);
2. повний цикл СППР за крок (рішення + журнал аудиту + метрики + детектор + план);
3. REST API (in-process TestClient, без мережі): GET /route/{напрямок} — запитів/с і затримка.
Результати: results/throughput.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from experiments.marl_common import RESULTS_DIR


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


def main():
    torch.set_num_threads(1)
    from service.dss import RoutingDSS
    dss = RoutingDSS()
    out = {"machine": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                       "python": platform.python_version(), "torch": torch.__version__, "threads": 1}}

    # 1. селектор: пакет 30 напрямків
    lat = []
    for _ in range(500):
        t = time.perf_counter()
        dss.selector.decide(dss.obs)
        lat.append((time.perf_counter() - t) * 1000)
    out["selector_batch30"] = {**percentiles(lat[50:]), "decisions_per_s": 30 / (np.mean(lat[50:]) / 1000)}

    # масштабування інференсу з розміром пакета
    one = np.stack([dss.scorer._make(dss.obs[a], dss.scorer.index[a], len(dss.agents)) for a in dss.agents])
    scaling = {}
    for size in (1, 30, 300, 1000):
        batch = np.resize(one, (size, one.shape[1]))
        ms = []
        for _ in range(100):
            t = time.perf_counter()
            dss.agent.probs_batch(batch)
            ms.append((time.perf_counter() - t) * 1000)
        scaling[str(size)] = {**percentiles(ms[10:]), "decisions_per_s": size / (np.mean(ms[10:]) / 1000)}
    out["inference_scaling"] = scaling

    # 2. повний цикл СППР за крок
    ms = []
    while not dss.finished:
        t = time.perf_counter()
        dss.step(1)
        ms.append((time.perf_counter() - t) * 1000)
    out["dss_full_step_30_calls"] = {**percentiles(ms), "calls_per_s": 30 / (np.mean(ms) / 1000)}

    # 3. REST API
    try:
        from fastapi.testclient import TestClient
        from service.api import app
        with TestClient(app) as client:
            client.get("/health")
            ms = []
            for i in range(300):
                t = time.perf_counter()
                r = client.get(f"/route/direction_{i % 30}")
                ms.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200
        out["api_route"] = {**percentiles(ms[20:]), "requests_per_s": 1000 / np.mean(ms[20:])}
    except ImportError:
        out["api_route"] = None

    (RESULTS_DIR / "throughput.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "machine"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
