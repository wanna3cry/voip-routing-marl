"""
Розрахунок агрегованих метрик якості з журналу викликів (CDR), п.1.6 плану.

Визначення (як у білінгових системах):
    ASR = відповіді / спроби
    NER = (спроби - збої мережі) / спроби          (абонент відповів, був зайнятий або не взяв)
    ACD = сумарна тривалість розмов / кількість відповідей, с
    PDD = середня затримка встановлення з'єднання, мс
Два режими:
- aggregate_cdr: пакетна агрегація таблиці CDR (pandas), будь-яке групування;
- RollingQualityMonitor: онлайн-метрики carriers у ковзному вікні останніх спроб
  (для панелі моніторингу, детектора аномалій і пріоритизації напрямків).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def aggregate_cdr(cdr: pd.DataFrame, by: list[str] | str = "carrier_id") -> pd.DataFrame:
    """
    Агрегує CDR. Потрібні колонки: outcome, acd_sec, pdd_ms; бажані: profit_cents, price_eur_per_min.
    Повертає спроби, ASR, NER, ACD (лише по відповідях), PDD, хвилини, прибуток.
    """
    df = cdr.copy()
    df["_answered"] = (df["outcome"] == "answered").astype(int)
    df["_net_fail"] = (df["outcome"] == "network_fail").astype(int)
    df["_minutes"] = df["acd_sec"].where(df["_answered"] == 1, 0.0) / 60.0
    agg = {"_answered": "sum", "_net_fail": "sum", "_minutes": "sum", "pdd_ms": "mean", "outcome": "size"}
    if "profit_cents" in df:
        agg["profit_cents"] = "sum"
    g = df.groupby(by).agg(agg).rename(columns={"outcome": "attempts"})
    out = pd.DataFrame({
        "спроби": g["attempts"],
        "ASR": g["_answered"] / g["attempts"],
        "NER": 1.0 - g["_net_fail"] / g["attempts"],
        "ACD, с": (g["_minutes"] * 60.0 / g["_answered"].replace(0, np.nan)).fillna(0.0),
        "PDD, мс": g["pdd_ms"],
        "хвилини": g["_minutes"],
    })
    if "profit_cents" in g:
        out["прибуток, €"] = g["profit_cents"] / 100.0
    return out


def aggregate_cdr_file(path, by: list[str] | str = "carrier_id", chunksize: int = 200_000) -> pd.DataFrame:
    """Те саме, що aggregate_cdr, але потоково по великому CSV (сума по чанках, потім ділення)."""
    by = [by] if isinstance(by, str) else list(by)
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, usecols=lambda c: c in set(by) | {
            "outcome", "acd_sec", "pdd_ms", "profit_cents"}):
        answered = chunk["outcome"] == "answered"
        parts.append(pd.DataFrame({
            **{b: chunk[b] for b in by},
            "attempts": 1, "answered": answered.astype(int),
            "net_fail": (chunk["outcome"] == "network_fail").astype(int),
            "minutes": chunk["acd_sec"].where(answered, 0.0) / 60.0,
            "pdd_sum": chunk["pdd_ms"], "profit": chunk.get("profit_cents", 0.0),
        }).groupby(by).sum())
    g = pd.concat(parts).groupby(level=list(range(len(by)))).sum()
    return pd.DataFrame({
        "спроби": g["attempts"], "ASR": g["answered"] / g["attempts"], "NER": 1 - g["net_fail"] / g["attempts"],
        "ACD, с": (g["minutes"] * 60 / g["answered"].replace(0, np.nan)).fillna(0.0),
        "PDD, мс": g["pdd_sum"] / g["attempts"], "хвилини": g["minutes"], "прибуток, €": g["profit"] / 100,
    })


class RollingQualityMonitor:
    """
    Ковзне вікно останніх `window` спроб на кожен carrier: онлайн ASR/NER/ACD/PDD.
    O(1) на оновлення (накопичувальні суми), пам'ять O(n_carriers * window).
    """

    def __init__(self, n_carriers: int, window: int = 300):
        self.n_carriers, self.window = n_carriers, window
        self._buf = [deque() for _ in range(n_carriers)]
        self._sums = np.zeros((n_carriers, 4))     # answered, net_fail, answered_acd_sec, pdd_ms
        self.total_attempts = np.zeros(n_carriers, dtype=int)

    def update(self, carrier: int, outcome: str, acd_sec: float, pdd_ms: float):
        """Додає результат однієї спроби."""
        answered = outcome == "answered"
        row = np.array([answered, outcome == "network_fail", acd_sec if answered else 0.0, pdd_ms], dtype=float)
        buf = self._buf[carrier]
        buf.append(row)
        self._sums[carrier] += row
        if len(buf) > self.window:
            self._sums[carrier] -= buf.popleft()
        self.total_attempts[carrier] += 1

    def update_from_infos(self, infos: dict):
        """Оновлення з info середовища за один крок (усі напрямки)."""
        for info in infos.values():
            self.update(info["carrier_id"], info["outcome"], info["acd"], info["pdd"])

    def snapshot(self) -> pd.DataFrame:
        """Поточні метрики у вікні; carriers без спроб мають NaN."""
        n = np.array([len(b) for b in self._buf], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            answered, net_fail, acd_sum, pdd_sum = self._sums.T
            return pd.DataFrame({
                "спроби у вікні": n.astype(int),
                "ASR": answered / n,
                "NER": 1.0 - net_fail / n,
                "ACD, с": np.where(answered > 0, acd_sum / np.maximum(answered, 1), np.nan),
                "PDD, мс": pdd_sum / n,
            })
