"""Reservation-aware section rotation and cross-scenario seat stability.

Two rules govern accepting a new repair order:

* Stands whose orders were already confirmed keep their original seats.  The
  remaining (free) seats are filled with the existing per-section round-robin
  rotation.
* A free seat may only be taken when every fitting scenario (each flip
  combination of the doubtful ballots) rotates the same stand into that seat.
  If the versions disagree on a seat it stays pending until the doubtful
  ballots are settled and the remaining seats are recomputed.
"""

from collections import defaultdict, deque

from src.domain.decision import RULE


def _rotation_order(records):
    """Section round-robin over the non-review stands, highest priority first."""
    sections = defaultdict(deque)
    priority_order = sorted(records, key=lambda row: (
        -row["repair_priority_probability"], row["next_rehearsal_hours"], row["id"],
    ))
    for row in priority_order:
        if not row["review"]:
            sections[row["section"]].append(row)
    order = deque(sections)
    rotated = []
    while order:
        section = order.popleft()
        slots = sections[section]
        rotated.append(slots.popleft())
        if slots:
            order.append(section)
    return rotated


def scenario_record_sets(result):
    """Return the per-stand records for every fitting scenario.

    The first entry is always the baseline (unflipped) scenario.
    """
    doubt = result.get("doubt")
    if not doubt or not doubt.get("scenarios"):
        return [{"scenario_id": "baseline", "records": result["records"]}]
    return [
        {"scenario_id": scenario["scenario_id"], "records": scenario["records"]}
        for scenario in doubt["scenarios"]
        if scenario["fit_error"] is None
    ]


def free_seat_positions(capacity, reserved_slot_indexes):
    """Seat indexes that remain after confirmed orders keep their seats."""
    reserved = {int(index) for index in reserved_slot_indexes}
    return [index for index in range(capacity) if index not in reserved]


def seatings_for_scenarios(result, capacity, reserved):
    """Map every free seat to the stand rotated into it under each scenario.

    Returns ``(seat_to_stands, record_lookup)`` where ``seat_to_stands[seat]``
    is the set of stand ids that the scenarios place at that seat, and
    ``record_lookup[scenario_id][stand_id]`` exposes the full stand record.
    """
    reserved_stands = {item["stand_id"] for item in reserved}
    free_positions = free_seat_positions(capacity, [item["slot_index"] for item in reserved])
    seat_to_stands = defaultdict(set)
    record_lookup = {}
    for scenario in scenario_record_sets(result):
        rotated = [
            row for row in _rotation_order(scenario["records"])
            if row["id"] not in reserved_stands
        ]
        record_lookup[scenario["scenario_id"]] = {row["id"]: row for row in scenario["records"]}
        for seat, row in zip(free_positions, rotated):
            seat_to_stands[seat].add(row["id"])
    return seat_to_stands, record_lookup


def stable_seats(result, capacity, reserved):
    """Seats where every scenario places the same stand."""
    seat_to_stands, _ = seatings_for_scenarios(result, capacity, reserved)
    return {
        seat: next(iter(stand_ids))
        for seat, stand_ids in sorted(seat_to_stands.items())
        if len(stand_ids) == 1
    }


def _probability_evidence(result, stand_id):
    """The stand's model probability under every fitting scenario."""
    evidence = []
    for scenario in scenario_record_sets(result):
        lookup = {row["id"]: row for row in scenario["records"]}
        if stand_id in lookup:
            evidence.append({
                "scenario_id": scenario["scenario_id"],
                "repair_priority_probability": lookup[stand_id]["repair_priority_probability"],
            })
    return evidence


def resolve_seat(result, capacity, reserved, stand_id):
    """Decide whether ``stand_id`` can occupy a free seat and on what basis.

    The returned dict carries a ``status`` and, for an acceptable order, the
    seat index plus the full comparison evidence to read back later.
    """
    seat_to_stands, record_lookup = seatings_for_scenarios(result, capacity, reserved)
    baseline_lookup = record_lookup.get("baseline", {})
    if stand_id not in baseline_lookup:
        return {"status": "unknown_stand", "stand_id": stand_id}
    if baseline_lookup[stand_id]["review"]:
        return {
            "status": "awaiting_second_comparison", "stand_id": stand_id,
            "needs_second_comparison_ids": sorted(
                row["id"] for row in result["records"] if row["review"]
            ),
        }

    candidate_seats = sorted(
        seat for seat, stand_ids in seat_to_stands.items() if stand_id in stand_ids
    )
    if not candidate_seats:
        return {"status": "no_free_seat", "stand_id": stand_id}

    # The stand must be the single, identical choice for that seat in every
    # fitted version before the order can be accepted.
    stable_seat = next(
        (seat for seat in candidate_seats if seat_to_stands[seat] == {stand_id}), None
    )
    if stable_seat is None:
        return {
            "status": "seat_unstable_pending_doubt_resolution", "stand_id": stand_id,
            "candidate_seats": candidate_seats,
            "seat_assignments": {
                seat: sorted(stand_ids) for seat, stand_ids in sorted(seat_to_stands.items())
            },
        }

    doubt = result.get("doubt") or {}
    return {
        "status": "accepted",
        "stand_id": stand_id,
        "slot_index": stable_seat,
        "basis": {
            "metric": RULE["metric"],
            "threshold": RULE["threshold"],
            "baseline_holdout_pair_log_loss": result["metrics"]["holdout_pair_log_loss"],
            "worst_holdout_pair_log_loss": doubt.get(
                "worst_holdout_pair_log_loss", result["metrics"]["holdout_pair_log_loss"]
            ),
            "all_scenarios_pass": doubt.get("all_scenarios_pass", True),
            "doubtful_observation_ids": doubt.get("doubtful_observation_ids", []),
            "scenario_count": doubt.get("scenario_count", 1),
            "probability_evidence": _probability_evidence(result, stand_id),
            "section": baseline_lookup[stand_id]["section"],
            "next_rehearsal_hours": baseline_lookup[stand_id]["next_rehearsal_hours"],
        },
    }
