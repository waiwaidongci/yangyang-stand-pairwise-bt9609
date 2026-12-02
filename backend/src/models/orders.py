"""Repair-bench order ledger.

Concurrency is arbitrated by the ``(run_id, slot_index)`` and
``(run_id, stand_id)`` unique constraints together with a run-level row lock in
the service layer; ``sequence_no`` records the global confirmation order used
when replacement ballots and new bookings race.
"""
from uuid import uuid4

from psycopg.types.json import Jsonb


ORDER_COLUMNS = (
    "id, run_id, slot_index, stand_id, section, sequence_no, source_run_id, "
    "reservation_key, basis, created_by, created_at"
)


def list_for_run(conn, run_id):
    return conn.execute(
        f"SELECT {ORDER_COLUMNS} FROM repair_orders WHERE run_id=%s ORDER BY slot_index",
        (run_id,),
    ).fetchall()


def insert(conn, run_id, decision, actor_id, source_run_id=None, reservation_key=None):
    """Insert one confirmed order; raise on a lost seat/stand race."""
    from psycopg import IntegrityError

    try:
        return conn.execute(
            f"""INSERT INTO repair_orders
            (id, run_id, slot_index, stand_id, section, source_run_id, reservation_key, basis, created_by)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING {ORDER_COLUMNS}""",
            (
                uuid4(), run_id, decision["slot_index"], decision["stand_id"],
                decision["basis"]["section"], source_run_id, reservation_key,
                Jsonb(decision["basis"]), actor_id,
            ),
        ).fetchone()
    except IntegrityError as error:
        raise ConflictError(str(error).split("\n", 1)[0]) from None


class ConflictError(Exception):
    """Raised when two bookings target the same seat or stand."""


def insert_reservation(conn, run_id, prior_order, source_run_id):
    """Carry a confirmed seat from a prior run into a recomputed run."""
    from psycopg import IntegrityError

    reservation_key = prior_order["reservation_key"] or f"carried:{prior_order['id']}"
    try:
        return conn.execute(
            f"""INSERT INTO repair_orders
            (id, run_id, slot_index, stand_id, section, source_run_id, reservation_key, basis, created_by)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING {ORDER_COLUMNS}""",
            (
                uuid4(), run_id, prior_order["slot_index"], prior_order["stand_id"],
                prior_order["section"], source_run_id, reservation_key,
                Jsonb(prior_order["basis"]), prior_order["created_by"],
            ),
        ).fetchone()
    except IntegrityError as error:
        raise ConflictError(str(error).split("\n", 1)[0]) from None
