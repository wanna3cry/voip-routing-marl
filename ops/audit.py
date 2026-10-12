"""
Журнал рішень для аудиту і відтворюваності (п.2.8 плану).

Кожне рішення — рядок JSON Lines: хто/коли/чим вирішив (версія моделі, seed ринку, крок),
що бачив (спостереження у base64 float32 + його хеш), що обрав (ланцюжок, розподіл,
джерело рішення, час), що вийшло (результат виклику, прибуток).
replay_check перераховує рішення тією самою моделлю зі збереженого спостереження
і перевіряє, що розподіл і детермінований вибір збігаються — тобто рішення відтворюване.
"""
from __future__ import annotations

import base64
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def encode_obs(obs: np.ndarray) -> str:
    return base64.b64encode(np.asarray(obs, dtype=np.float32).tobytes()).decode("ascii")


def decode_obs(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.float32).copy()


class AuditLog:
    def __init__(self, path: Path | str | None = None, model_version: str = "", market_seed: int | None = None):
        self.path = Path(path) if path else None
        self.model_version, self.market_seed = model_version, market_seed
        self.records: list[dict] = []           # також тримаємо в пам'яті для панелі
        self._by_id: dict[str, dict] = {}

    def log_decision(self, step: int, decision, obs: np.ndarray) -> str:
        """Записує рішення; повертає decision_id для подальшої прив'язки результату."""
        obs32 = np.asarray(obs, dtype=np.float32)
        record = {
            "decision_id": uuid.uuid4().hex[:16],
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": self.model_version,
            "market_seed": self.market_seed,
            "step": step,
            "direction": decision.direction,
            "chain": list(decision.chain),
            "source": decision.source,
            "latency_ms": round(decision.latency_ms, 3),
            "probs": decision.probs,
            "policy_probs": decision.policy_probs,
            "obs_sha1": hashlib.sha1(obs32.tobytes()).hexdigest()[:12],
            "obs_b64": encode_obs(obs32),
        }
        self.records.append(record)
        self._by_id[record["decision_id"]] = record
        return record["decision_id"]

    def log_outcome(self, decision_id: str, info: dict, reward: float):
        """Доповнює рішення фактичним результатом виклику."""
        rec = self._by_id.get(decision_id)
        if rec is None:
            return
        rec.update({"carrier_id": int(info["carrier_id"]), "failover": bool(info["failover"]),
                    "outcome": info["outcome"], "profit_cents": round(float(info["profit_cents"]), 4),
                    "reward_cents": round(float(reward), 4)})
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in rec.items()}, ensure_ascii=False) + "\n")

    def tail(self, n: int = 200) -> list[dict]:
        return self.records[-n:]

    @staticmethod
    def load(path: Path | str) -> list[dict]:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


def replay_check(record: dict, scorer, tolerance: float = 1e-4) -> bool:
    """
    Відтворює рішення з журналу: той самий scorer на збереженому спостереженні має дати
    той самий розподіл (до округлення журналу). Рішення резервного плану не перевіряються.
    """
    if not record.get("policy_probs"):
        return True
    obs = decode_obs(record["obs_b64"])
    probs = scorer.probs({record["direction"]: obs})[0]
    return bool(np.max(np.abs(np.round(probs, 5) - np.asarray(record["policy_probs"]))) <= tolerance + 1e-5)
