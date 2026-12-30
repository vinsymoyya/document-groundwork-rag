"""Content-free telemetry for one application instance. Run reports offline."""

import hashlib
import math
import sqlite3
import time
from contextlib import closing


def assign(session_id, experiment, percent):
    if not 0 <= percent <= 100:
        raise ValueError("Candidate percentage must be between 0 and 100")
    bucket = int.from_bytes(hashlib.sha256(f"{experiment}:{session_id}".encode()).digest()[:8], "big")
    return "B" if bucket % 100 < percent else "A"


class Monitor:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events(
                    turn TEXT PRIMARY KEY, cohort TEXT NOT NULL, experiment TEXT NOT NULL,
                    variant TEXT NOT NULL, outcome TEXT NOT NULL, ms INTEGER NOT NULL,
                    created INTEGER NOT NULL, feedback TEXT
                );
                CREATE INDEX IF NOT EXISTS by_experiment ON events(experiment,created);
            """)

    def record(self, turn, cohort, experiment, variant, outcome, ms):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,NULL)",
                (turn, cohort, experiment, variant, outcome, ms, int(time.time())),
            )

    def rate(self, turn, cohort, value):
        with closing(sqlite3.connect(self.path)) as db, db:
            return (
                db.execute(
                    """UPDATE events SET feedback=? WHERE turn=? AND cohort=?
                               AND (feedback IS NULL OR feedback=?) AND outcome!='model_error'""",
                    (value, turn, cohort, value),
                ).rowcount
                == 1
            )

    def report(self, experiment, since=0):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """SELECT cohort,variant,outcome,ms,feedback FROM events
                             WHERE experiment=? AND created>=? ORDER BY ms""",
                (experiment, since),
            ).fetchall()
        result = {}
        for arm in "AB":
            group = [r for r in rows if r[1] == arm]
            if not group:
                continue
            exposed = {r[0] for r in group}
            helpful = {r[0] for r in group if r[4] == "helpful"}
            rated = {r[0] for r in group if r[4]}
            result[arm] = {
                "turns": len(group),
                "sessions": len(exposed),
                "rated_sessions": len(rated),
                "helpful_sessions": len(helpful),
                "helpful_per_exposed": len(helpful) / len(exposed),
                "p95_ms": group[math.ceil(0.95 * len(group)) - 1][3],
                "outcomes": {o: sum(r[2] == o for r in group) for o in sorted({r[2] for r in group})},
                "feedback": {v: sum(r[4] == v for r in group) for v in sorted({r[4] for r in group if r[4]})},
            }
        return result

    def purge(self, before):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("DELETE FROM events WHERE created<?", (before,)).rowcount
