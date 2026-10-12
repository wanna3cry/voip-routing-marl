"""
Режим human-in-the-loop (п.4.5 плану): оператор переглядає рекомендації системи і
- приймає або відхиляє рекомендацію (зворотний зв'язок для оцінки довіри до моделі);
- блокує carrier для напрямку або знімає блокування;
- закріплює carrier за напрямком (ручний маршрут) або знімає закріплення.
Усі дії зберігаються в SQLite (хто, коли, що, коментар, до якого рішення) і
перетворюються на обмеження для онлайн-селектора і плану маршрутів.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ops.constraints import ContractConstraints

ACTIONS = ("accept", "reject", "block", "unblock", "pin", "unpin")
ACTION_TEXT = {"accept": "прийнято", "reject": "відхилено", "block": "заблоковано", "unblock": "розблоковано",
               "pin": "закріплено", "unpin": "закріплення знято"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    operator TEXT NOT NULL,
    action TEXT NOT NULL,
    direction TEXT NOT NULL,
    carrier INTEGER,
    decision_id TEXT,
    comment TEXT
)
"""


class FeedbackStore:
    def __init__(self, path: Path | str = ":memory:"):
        # check_same_thread=False: сервіс FastAPI і Streamlit звертаються з різних потоків
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(SCHEMA)
        self.conn.commit()

    def add(self, action: str, direction: str, carrier: int | None = None, operator: str = "operator",
            decision_id: str | None = None, comment: str = "") -> int:
        if action not in ACTIONS:
            raise ValueError(f"невідома дія {action}")
        cur = self.conn.execute(
            "INSERT INTO feedback (ts, operator, action, direction, carrier, decision_id, comment) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), operator, action, direction,
             carrier, decision_id, comment))
        self.conn.commit()
        return int(cur.lastrowid)

    def rows(self, limit: int = 500) -> list[dict]:
        cur = self.conn.execute(
            "SELECT id, ts, operator, action, direction, carrier, decision_id, comment "
            "FROM feedback ORDER BY id DESC LIMIT ?", (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def acceptance_rate(self) -> float | None:
        """Частка прийнятих рекомендацій серед оцінених оператором."""
        acc, rej = (self.conn.execute("SELECT COUNT(*) FROM feedback WHERE action=?", (a,)).fetchone()[0]
                    for a in ("accept", "reject"))
        return acc / (acc + rej) if acc + rej else None

    def apply_to(self, constraints: ContractConstraints) -> ContractConstraints:
        """Відтворює поточні блокування і закріплення з історії дій (в хронологічному порядку)."""
        blocked, pinned = set(), {}
        for r in reversed(self.rows(limit=100_000)):
            key = (r["direction"], r["carrier"])
            if r["action"] == "block":
                blocked.add(key)
            elif r["action"] == "unblock":
                blocked.discard(key)
            elif r["action"] == "pin":
                pinned[r["direction"]] = r["carrier"]
            elif r["action"] == "unpin":
                pinned.pop(r["direction"], None)
        constraints.blocked, constraints.pinned = blocked, pinned
        return constraints
