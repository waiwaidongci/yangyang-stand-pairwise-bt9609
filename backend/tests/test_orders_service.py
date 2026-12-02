"""Service-layer tests for repair-bench booking, concurrency and read-back."""
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.domain import algorithm
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows
from src.enums import Verdict
from src.errors import Problem
from src.schemas.orders import OrderInput
from src.services import orders as order_service
from tests import fakes


ACTOR = uuid4()


@pytest.fixture
def env(monkeypatch):
    state = fakes.FakeState()
    monkeypatch.setattr(order_service, "pool", fakes.FakePool(state))

    def fake_retrieve(conn, run_id):
        return state.reviews.get(run_id)

    monkeypatch.setattr(order_service.reviews, "retrieve", fake_retrieve)
    return state


def _approve(state, run_id, result, *, eligible=True):
    state.runs[run_id] = fakes.approved_run(run_id, result, eligible=eligible)
    state.reviews[run_id] = {"run_id": run_id, "verdict": Verdict.APPROVE,
                             "note": "all scenarios passed", "reviewer": "reviewer"}


def _input(stand_id, capacity=5, **extra):
    return OrderInput(stand_id=stand_id, capacity=capacity, **extra)


def test_booking_returns_seat_and_full_basis_then_reads_back(env):
    run_id = uuid4()
    result = algorithm.evaluate(sample_rows(), Parameters())
    _approve(env, run_id, result)

    # Choose a stand the baseline rotates into a free seat.
    from src.domain import seating
    seat, stand = next(iter(seating.stable_seats(result, 5, []).items()))
    response = order_service.book(run_id, _input(stand), ACTOR)
    assert response["order"]["slot_index"] == seat
    assert response["order"]["stand_id"] == stand
    assert response["order"]["basis"]["threshold"] == 0.66
    assert response["dataset_sha256"] == "a" * 64

    ledger = order_service.ledger(run_id, 5)
    assert [o["stand_id"] for o in ledger["confirmed_orders"]] == [stand]
    assert ledger["reserved_seats"][0]["slot_index"] == seat
    assert seat not in ledger["stable_free_seats"]


def test_duplicate_seat_race_is_rejected(env):
    run_id = uuid4()
    result = algorithm.evaluate(sample_rows(), Parameters())
    _approve(env, run_id, result)
    from src.domain import seating
    stable = seating.stable_seats(result, 5, [])
    first_stand = stable[0]

    order_service.book(run_id, _input(first_stand), ACTOR)
    # A second stand that would also target an occupied seat must lose the race.
    seat_to_stands, _ = seating.seatings_for_scenarios(result, 5, [
        {"slot_index": 0, "stand_id": first_stand}
    ])
    contender = next(iter(seat_to_stands.get(0, ()))) if seat_to_stands.get(0) else None
    if contender is not None:
        with pytest.raises(Problem) as exc:
            order_service.book(run_id, _input(contender), ACTOR)
        assert exc.value.code in {"order_conflict", "seat_unstable", "no_free_seat"}


def test_unapproved_run_cannot_book(env):
    run_id = uuid4()
    result = algorithm.evaluate(sample_rows(), Parameters())
    env.runs[run_id] = fakes.approved_run(run_id, result)  # no review row
    with pytest.raises(Problem, match="approval"):
        order_service.book(run_id, _input("stand-01"), ACTOR)


def test_gate_failure_blocks_booking(env):
    run_id = uuid4()
    result = algorithm.evaluate(sample_rows(), Parameters())
    _approve(env, run_id, result, eligible=False)
    with pytest.raises(Problem) as exc:
        order_service.book(run_id, _input("stand-01"), ACTOR)
    assert exc.value.code == "gate_not_met"


def test_late_ballot_recompute_keeps_prior_seats_reserved(env):
    prior_run_id = uuid4()
    new_run_id = uuid4()
    result = algorithm.evaluate(sample_rows(), Parameters())
    _approve(env, prior_run_id, result)
    _approve(env, new_run_id, result)

    from src.domain import seating
    stable = seating.stable_seats(result, 5, [])
    assert len(stable) >= 2
    first_seat, first_stand = sorted(stable.items())[0]
    second_stand = sorted(stable.items())[1][1]

    # The first shift confirms one order at its original seat.
    order_service.book(prior_run_id, _input(first_stand), ACTOR)

    # The late-ballot run carries that seat as a reservation; another, distinct
    # stable stand is booked into a remaining free seat.
    response = order_service.book(
        new_run_id,
        OrderInput(stand_id=second_stand, capacity=5, carry_from_run_id=prior_run_id),
        ACTOR,
    )
    carried = [r for r in response["reservation"] if r["stand_id"] == first_stand]
    assert carried and carried[0]["slot_index"] == first_seat
    assert response["order"]["stand_id"] == second_stand
    assert response["order"]["slot_index"] != first_seat
    assert response["order"]["source_run_id"] == prior_run_id

    ledger = order_service.ledger(new_run_id, 5)
    reserved_indexes = [r["slot_index"] for r in ledger["reserved_seats"]]
    assert first_seat in reserved_indexes
    # The reserved seat is never offered as a free, rebookable seat.
    assert first_seat not in ledger["stable_free_seats"]


def test_carrying_same_reservation_twice_is_idempotent(env):
    prior_run_id = uuid4()
    new_run_id = uuid4()
    result = algorithm.evaluate(sample_rows(), Parameters())
    _approve(env, prior_run_id, result)
    _approve(env, new_run_id, result)

    from src.domain import seating
    stable = seating.stable_seats(result, 5, [])
    first_stand = sorted(stable.items())[0][1]
    second_stand = sorted(stable.items())[1][1]
    third_stand = sorted(stable.items())[2][1] if len(stable) > 2 else second_stand

    order_service.book(prior_run_id, _input(first_stand), ACTOR)
    order_service.book(
        new_run_id,
        OrderInput(stand_id=second_stand, capacity=5, carry_from_run_id=prior_run_id),
        ACTOR,
    )
    # Carrying the same prior run again must not duplicate the reserved seat.
    order_service.book(
        new_run_id,
        OrderInput(stand_id=third_stand, capacity=5, carry_from_run_id=prior_run_id),
        ACTOR,
    )
    ledger = order_service.ledger(new_run_id, 5)
    carried = [r for r in ledger["reserved_seats"] if r["stand_id"] == first_stand]
    assert len(carried) == 1
