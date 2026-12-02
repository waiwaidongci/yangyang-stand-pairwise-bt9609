"""Repair-bench booking service.

A booking is only accepted for an approved run whose every doubt scenario
passes the handoff threshold, and only into a free seat that is stable across
all fitted scenarios.  Confirmed orders keep their original seats when a later
batch (e.g. late ballots) is recomputed; the recomputed free seats simply skip
those reserved seats.
"""
from src.database import pool
from src.domain import seating
from src.enums import Verdict
from src.errors import Problem
from src.models import audit, orders, reviews, runs


def _load_approved_run(conn, run_id):
    run = runs.retrieve(conn, run_id, lock=True)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "release_not_approved", "Booking requires reviewer approval.")
    if not run["report"]["handoff"]["eligible"]:
        raise Problem(409, "gate_not_met", "Not every doubt scenario passed the handoff threshold.")
    return run


def _reservations(conn, run_id, carry_from_run_id):
    """Confirmed orders occupying seats. Optionally carry a prior run's seats."""
    reserved = []
    for item in orders.list_for_run(conn, run_id):
        reserved.append({
            "slot_index": item["slot_index"], "stand_id": item["stand_id"],
            "reservation_key": item["reservation_key"],
        })
    if carry_from_run_id is not None:
        if carry_from_run_id == run_id:
            raise Problem(422, "invalid_reservation", "A run cannot reserve seats from itself.")
        prior = orders.list_for_run(conn, carry_from_run_id)
        if not prior:
            raise Problem(404, "reservation_missing", "The source run has no confirmed orders to carry.")
        known_keys = {(item["slot_index"], item["stand_id"]) for item in reserved}
        for item in prior:
            if (item["slot_index"], item["stand_id"]) in known_keys:
                # Idempotent: the same carried seat is never inserted twice.
                continue
            if item["slot_index"] in {entry["slot_index"] for entry in reserved}:
                raise Problem(409, "reservation_conflict",
                              "A carried reservation collides with a seat already occupied in this run.")
            # Persist the carried seat in the new run's ledger so read-back and
            # subsequent recomputes keep treating it as occupied.
            orders.insert_reservation(
                conn, run_id, item, source_run_id=carry_from_run_id,
            )
            reserved.append({
                "slot_index": item["slot_index"], "stand_id": item["stand_id"],
                "reservation_key": item["reservation_key"],
            })
    return reserved


def book(run_id, data, actor_id):
    with pool.connection() as conn:
        run = _load_approved_run(conn, run_id)
        capacity = data.capacity
        reserved = _reservations(conn, run_id, data.carry_from_run_id)
        reserved_indexes = [item["slot_index"] for item in reserved]
        if any(index >= capacity for index in reserved_indexes):
            raise Problem(409, "capacity_shrunk", "Reserved seats exceed the requested capacity.")

        result = {"records": run["report"]["artifact"]["records"],
                  "metrics": run["report"]["metrics"],
                  "doubt": run["report"].get("doubt"),
                  "handoff": run["report"]["handoff"]}
        decision = seating.resolve_seat(result, capacity, reserved, data.stand_id)
        status = decision["status"]
        if status != "accepted":
            code = {
                "unknown_stand": (404, "unknown_stand"),
                "awaiting_second_comparison": (409, "awaiting_second_comparison"),
                "no_free_seat": (409, "no_free_seat"),
                "seat_unstable_pending_doubt_resolution": (409, "seat_unstable"),
            }.get(status, (409, "seat_unavailable"))
            raise Problem(code[0], code[1], f"Order not accepted: {status.replace('_', ' ')}.", details=decision)

        try:
            order = orders.insert(
                conn, run_id, decision, actor_id,
                source_run_id=data.carry_from_run_id,
                reservation_key=data.reservation_key,
            )
        except orders.ConflictError:
            raise Problem(409, "order_conflict",
                          "Another confirmed order already took that seat or stand.") from None
        audit.record(conn, actor_id, "repair_order.booked", run_id, {
            "stand_id": data.stand_id, "slot_index": decision["slot_index"],
            "sequence_no": order["sequence_no"],
        })
        return {
            "order": order,
            "capacity": capacity,
            "dataset_sha256": run["report"]["dataset_sha256"],
            "reservation": reserved,
            "stable_seats": seating.stable_seats(result, capacity, reserved),
        }


def ledger(run_id, capacity):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id)
        if run is None:
            raise Problem(404, "run_missing", "Run was not found.")
        confirmed = orders.list_for_run(conn, run_id)
        result = {"records": run["report"]["artifact"]["records"],
                  "metrics": run["report"]["metrics"],
                  "doubt": run["report"].get("doubt"),
                  "handoff": run["report"]["handoff"]}
        reserved = [{"slot_index": item["slot_index"], "stand_id": item["stand_id"],
                     "reservation_key": item["reservation_key"]} for item in confirmed]
        stable = seating.stable_seats(result, capacity, reserved) if run["report"]["handoff"]["eligible"] else {}
    return {
        "run_id": run_id,
        "capacity": capacity,
        "dataset_sha256": run["report"]["dataset_sha256"],
        "handoff_eligible": run["report"]["handoff"]["eligible"],
        "confirmed_orders": confirmed,
        "reserved_seats": reserved,
        "stable_free_seats": stable,
        "pending_seats": [
            seat for seat in seating.free_seat_positions(capacity, [r["slot_index"] for r in reserved])
            if seat not in stable
        ],
    }
