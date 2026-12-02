"""Domain-level tests for doubtful-ballot scenarios and seat stability."""
import pytest

from src.domain import algorithm, decision, seating
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows


@pytest.fixture(scope="module")
def rows():
    return sample_rows()


def test_baseline_matches_single_fit_and_passes_gate(rows):
    result = algorithm.evaluate(rows, Parameters())
    assert result["metrics"]["holdout_pair_log_loss"] == pytest.approx(0.375618, abs=1e-6)
    handoff = decision.handoff(result)
    assert handoff["eligible"] is True
    assert result["doubt"]["scenario_count"] == 1
    assert result["doubt"]["all_scenarios_pass"] is True
    # The sparse stand is always flagged for a second comparison.
    assert "stand-12" in handoff["review_ids"]


def test_three_doubtful_ballots_produce_eight_scenarios(rows):
    doubtful = [row["id"] for row in rows[:3]]
    result = algorithm.evaluate(rows, Parameters(doubtful_observation_ids=doubtful))
    assert result["doubt"]["scenario_count"] == 8
    flipped_lengths = [len(s["flipped_observation_ids"]) for s in result["doubt"]["scenarios"]]
    assert sorted(flipped_lengths) == [0, 1, 1, 1, 2, 2, 2, 3]
    assert all(s["holdout_pair_log_loss"] is not None for s in result["doubt"]["scenarios"])
    assert decision.handoff(result)["eligible"] is True


def test_six_doubtful_ballots_produce_64_scenarios(rows):
    doubtful = [row["id"] for row in rows[:6]]
    result = algorithm.evaluate(rows, Parameters(doubtful_observation_ids=doubtful))
    assert result["doubt"]["scenario_count"] == 64
    assert result["doubt"]["all_scenarios_pass"] is True


def test_unknown_doubtful_id_is_rejected(rows):
    with pytest.raises(ValueError, match="Unknown doubtful observation id"):
        algorithm.evaluate(rows, Parameters(doubtful_observation_ids=["missing-999"]))


def test_more_than_six_doubtful_ballots_are_rejected(rows):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Parameters(doubtful_observation_ids=[r["id"] for r in rows[:7]])


def test_duplicate_and_malformed_doubtful_ids_are_rejected(rows):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Parameters(doubtful_observation_ids=["vote-001", "vote-001"])
    with pytest.raises(ValidationError):
        Parameters(doubtful_observation_ids=["bad id!"])


def test_duplicate_doubtful_ids_fail_at_analysis_even_if_constructed(rows):
    params = Parameters.model_construct(
        shrinkage=0.12, doubtful_observation_ids=["vote-001", "vote-001"]
    )
    with pytest.raises(ValueError, match="unique"):
        algorithm.evaluate(rows, params)


def test_review_stand_cannot_book(rows):
    result = algorithm.evaluate(rows, Parameters())
    decision_obj = seating.resolve_seat(result, 5, [], "stand-12")
    assert decision_obj["status"] == "awaiting_second_comparison"


def test_reserved_seat_is_skipped_and_excludes_its_stand(rows):
    result = algorithm.evaluate(rows, Parameters())
    reserved = [{"slot_index": 2, "stand_id": "stand-11"}]
    free = seating.free_seat_positions(5, [2])
    assert free == [0, 1, 3, 4]
    seat_to_stands, _ = seating.seatings_for_scenarios(result, 5, reserved)
    placed = {stand for ids in seat_to_stands.values() for stand in ids}
    assert "stand-11" not in placed
    assert 2 not in seat_to_stands


def test_stable_seat_acceptance_carries_comparison_basis(rows):
    doubtful = [row["id"] for row in rows[:3]]
    result = algorithm.evaluate(rows, Parameters(doubtful_observation_ids=doubtful))
    stable = seating.stable_seats(result, 5, [])
    assert stable, "at least one seat should be stable across scenarios"
    seat, stand = next(iter(stable.items()))
    decision_obj = seating.resolve_seat(result, 5, [], stand)
    assert decision_obj["status"] == "accepted"
    assert decision_obj["slot_index"] == seat
    basis = decision_obj["basis"]
    assert basis["threshold"] == decision.RULE["threshold"]
    assert basis["scenario_count"] == 8
    assert {e["scenario_id"] for e in basis["probability_evidence"]} == {
        s["scenario_id"] for s in result["doubt"]["scenarios"]
    }


def test_rotation_covers_four_sections_in_first_four_seats(rows):
    result = algorithm.evaluate(rows, Parameters())
    seat_to_stands, _ = seating.seatings_for_scenarios(result, 5, [])
    sections = {r["id"]: r["section"] for r in result["records"]}
    first_four = [next(iter(seat_to_stands[seat])) for seat in range(4)]
    assert len({sections[stand] for stand in first_four}) == 4
