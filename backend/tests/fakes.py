"""Minimal in-memory stand-ins for the PostgreSQL connection pool.

Only the SQL shapes used by the repair-order service are supported.  This lets
the full service layer (approval gate, seat arbitration, concurrency rules and
read-back) be exercised without a running PostgreSQL or Redis.
"""
from types import SimpleNamespace
from uuid import uuid4


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class FakeConn:
    def __init__(self, state):
        self.state = state

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        state = self.state
        compact = " ".join(sql.split())

        if compact.startswith("SELECT * FROM runs WHERE id=%s FOR UPDATE"):
            run = state.runs.get(params[0])
            return FakeResult([dict(run)] if run else [])
        if compact.startswith("SELECT * FROM runs WHERE id=%s"):
            run = state.runs.get(params[0])
            return FakeResult([dict(run)] if run else [])
        if compact.startswith("SELECT r.run_id"):
            review = state.reviews.get(params[0])
            return FakeResult([dict(review)] if review else [])
        if compact.startswith("SELECT") and "repair_orders" in compact and "ORDER BY slot_index" in compact:
            rows = [dict(o) for o in state.orders.values() if o["run_id"] == params[0]]
            rows.sort(key=lambda o: o["slot_index"])
            return FakeResult(rows)
        if compact.startswith("INSERT INTO repair_orders"):
            (_id, run_id, slot_index, stand_id, section, source_run_id,
             reservation_key, basis, created_by) = params
            basis = basis.obj if hasattr(basis, "obj") else basis
            if any(o["run_id"] == run_id and o["slot_index"] == slot_index
                   for o in state.orders.values()):
                from psycopg import IntegrityError
                raise IntegrityError("duplicate slot")
            if any(o["run_id"] == run_id and o["stand_id"] == stand_id
                   for o in state.orders.values()):
                from psycopg import IntegrityError
                raise IntegrityError("duplicate stand")
            order = {
                "id": _id, "run_id": run_id, "slot_index": slot_index,
                "stand_id": stand_id, "section": section,
                "sequence_no": state.next_sequence(), "source_run_id": source_run_id,
                "reservation_key": reservation_key, "basis": basis,
                "created_by": created_by, "created_at": state.now(),
            }
            state.orders[_id] = order
            return FakeResult([dict(order)])
        if compact.startswith("INSERT INTO audit_events"):
            state.audit.append(params)
            return FakeResult([])
        raise AssertionError(f"Unsupported SQL in fake: {compact[:80]}")


class FakePool:
    def __init__(self, state):
        self.state = state

    def connection(self):
        return FakeConn(self.state)


class FakeState:
    def __init__(self):
        self.runs = {}
        self.reviews = {}
        self.orders = {}
        self.audit = []
        self._sequence = 0

    def next_sequence(self):
        self._sequence += 1
        return self._sequence

    def now(self):
        import datetime
        return datetime.datetime(2026, 12, 2, tzinfo=datetime.timezone.utc)


def approved_run(run_id, result, *, eligible=True):
    return {
        "id": run_id,
        "report": {
            "dataset_sha256": "a" * 64,
            "metrics": result["metrics"],
            "handoff": {"eligible": eligible, "threshold": 0.66},
            "doubt": result.get("doubt"),
            "artifact": {"records": result["records"]},
        },
    }
