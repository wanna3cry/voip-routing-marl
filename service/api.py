"""
REST API серверної частини СППР (п.4.2 плану): сервіс агентів, збору метрик і рекомендацій.

Запуск з кореня проєкту:
    uvicorn service.api:app --port 8000
Документація ендпоінтів (Swagger UI): http://127.0.0.1:8000/docs

Пакетний перерахунок плану за розкладом (п.2.4): фонове завдання раз на
REPLAN_INTERVAL_S секунд (у продакшні — cron або планувальник оркестратора).
"""
from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from ops.economics import economic_effect
from ops.feedback import ACTIONS
from service.dss import RoutingDSS

REPLAN_INTERVAL_S = float(os.environ.get("REPLAN_INTERVAL_S", "900"))   # 15 хв
STATE: dict = {"dss": None}


def dss() -> RoutingDSS:
    if STATE["dss"] is None:
        STATE["dss"] = RoutingDSS()
    return STATE["dss"]


async def _replan_loop():
    """Фоновий перерахунок плану маршрутів для пріоритетних напрямків."""
    while True:
        await asyncio.sleep(REPLAN_INTERVAL_S)
        d = dss()
        with d.lock:
            d.replanner.replan(d.t, d.obs)
            d.selector.fallback_plan = d.replanner.plan.chains()


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(_replan_loop())
    yield
    task.cancel()


app = FastAPI(title="СППР маршрутизації VoIP-трафіку", version="1.0", lifespan=lifespan)


class SessionRequest(BaseModel):
    market_seed: int = 5000
    scenario: str = Field("stationary", pattern="^(stationary|quality_drop|peak_load)$")
    coordination: str = Field("arbiter", pattern="^(none|arbiter)$")
    budget_ms: float = Field(50.0, gt=0)
    asr_floor: float | None = Field(None, ge=0, le=1)
    online_update: bool = False


class FeedbackRequest(BaseModel):
    action: str
    direction: str
    carrier: int | None = None
    operator: str = "operator"
    decision_id: str | None = None
    comment: str = ""


def _check_direction(direction: str):
    if direction not in dss().agents:
        raise HTTPException(404, f"невідомий напрямок {direction}")


@app.get("/", include_in_schema=False)
def root():
    """Корінь сервісу веде на інтерактивну документацію (Swagger UI)."""
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    d = dss()
    return {"status": "ok", "model_version": d.model_version, "step": d.t, "finished": d.finished}


@app.post("/session")
def new_session(req: SessionRequest):
    """Нова сесія роботи на іншому ринку / сценарії."""
    STATE["dss"] = RoutingDSS(market_seed=req.market_seed, scenario=req.scenario, coordination=req.coordination,
                              budget_ms=req.budget_ms, asr_floor=req.asr_floor, online_update=req.online_update)
    return health()


@app.post("/simulate")
def simulate(steps: int = Query(10, ge=1, le=200)):
    """Прогнати n кроків трафіку через систему; повертає нові сповіщення."""
    alerts = dss().step(steps)
    return {"step": dss().t, "new_alerts": [a.to_dict() for a in alerts]}


@app.get("/route/{direction}")
def route(direction: str):
    """Рекомендований ланцюжок маршрутів для виклику напрямку (онлайн-вибір)."""
    _check_direction(direction)
    return dss().recommend(direction)


@app.get("/kpis")
def kpis():
    return dss().kpis()


@app.get("/directions")
def directions():
    return dss().directions_table().reset_index().to_dict(orient="records")


@app.get("/carriers")
def carriers():
    return dss().carriers_table().reset_index().fillna(0).to_dict(orient="records")


@app.get("/plan")
def plan(fmt: str = Query("json", pattern="^(json|csv|kamailio)$")):
    """Поточний маршрутний план: JSON, узагальнений CSV або dr_rules для Kamailio/OpenSIPS."""
    p = dss().replanner.plan
    if fmt == "csv":
        return PlainTextResponse(p.to_csv(), media_type="text/csv")
    if fmt == "kamailio":
        return PlainTextResponse(p.to_kamailio_dr_rules(), media_type="text/csv")
    return PlainTextResponse(p.to_json(), media_type="application/json")


@app.post("/plan/recompute")
def recompute(all_directions: bool = False):
    d = dss()
    with d.lock:
        p = d.replanner.replan(d.t, d.obs, force_all=all_directions)
        d.selector.fallback_plan = p.chains()
    return {"version": p.version, "recomputed": p.recomputed}


@app.get("/alerts")
def alerts(limit: int = Query(100, ge=1, le=1000)):
    return [a.to_dict() for a in reversed(dss().detector.alerts)][:limit]


@app.get("/audit")
def audit(limit: int = Query(50, ge=1, le=1000)):
    """Останні записи журналу рішень (без закодованих спостережень)."""
    return [{k: v for k, v in r.items() if k != "obs_b64"} for r in dss().audit.tail(limit)]


@app.get("/audit/replay")
def audit_replay(limit: int = Query(100, ge=1, le=1000)):
    return dss().replay_audit(limit)


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    """Дія оператора (human-in-the-loop): accept/reject/block/unblock/pin/unpin."""
    if req.action not in ACTIONS:
        raise HTTPException(422, f"дія має бути однією з {ACTIONS}")
    _check_direction(req.direction)
    if req.action in ("block", "unblock", "pin") and req.carrier is None:
        raise HTTPException(422, "для цієї дії потрібен carrier")
    d = dss()
    fid = d.feedback.add(req.action, req.direction, req.carrier, req.operator, req.decision_id, req.comment)
    d.feedback.apply_to(d.constraints)
    return {"id": fid, "blocked": sorted(map(list, d.constraints.blocked)), "pinned": d.constraints.pinned}


@app.get("/feedback")
def feedback_list(limit: int = Query(100, ge=1, le=1000)):
    return dss().feedback.rows(limit)


@app.get("/economics")
def economics(attempts_per_day: float = Query(100_000, gt=0), implementation_eur: float = 0.0,
              monthly_opex_eur: float = 0.0):
    """Очікуваний ефект за результатами парного порівняння IPPO з LCR з порогом ASR."""
    import json
    stats_path = Path(__file__).parent.parent / "results" / "marl_stats.json"
    if not stats_path.exists():
        raise HTTPException(404, "немає results/marl_stats.json")
    s = json.loads(stats_path.read_text(encoding="utf-8"))["ippo_stochastic_vs_lcr_asr_floor"]
    base_path = stats_path.with_name("marl_baseline_reference.json")
    base = json.loads(base_path.read_text(encoding="utf-8"))["lcr_asr_floor"]["mean_step_reward"] \
        if base_path.exists() else None
    return economic_effect(s["mean_diff_cents"], tuple(s["ci95"]), attempts_per_day,
                           implementation_eur, monthly_opex_eur, baseline_cents=base).to_dict()
