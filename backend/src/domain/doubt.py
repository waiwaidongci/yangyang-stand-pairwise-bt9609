"""Doubtful comparison ballots and every flip combination.

A scheduling shift may suspect that at most ``MAX_DOUBTFUL`` pairwise ballots
were recorded with the winner and loser reversed.  Each ballot can stay as
recorded or be flipped, producing ``2 ** k`` fitting scenarios.  Every scenario
is validated against the *same* unordered-pair holdout split and a scenario is
only accepted when it meets the original handoff threshold.
"""

from collections import Counter, defaultdict
from itertools import product

import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit

from src.domain.algorithm import SEED, check_connected, fit
from src.domain.numeric import number


MAX_DOUBTFUL = 6


def build_holdout(positions, pairs, groups, observed, stands):
    """Pick one connected, two-class unordered-pair holdout split.

    The split is computed once and reused for every flip scenario so that all
    scenarios are re-validated on the exact same holdout pairs.
    """
    splitter = GroupShuffleSplit(n_splits=12, test_size=.22, random_state=SEED)
    for train, holdout in splitter.split(positions, groups=groups):
        try:
            check_connected([pairs[pos] for pos in train], stands)
        except ValueError:
            continue
        if len(set(observed[train])) == 2:
            return train, holdout
    raise ValueError("Each stand needs enough distinct partners for a connected pair holdout.")


def flipped_labels(observed, flip_positions):
    """Return the label vector with the requested row positions reversed."""
    result = np.array(observed, copy=True)
    if flip_positions:
        flip_positions = np.asarray(sorted(flip_positions), dtype=int)
        result[flip_positions] = 1 - result[flip_positions]
    return result


def _stand_review_flags(stands, pairs):
    partners = defaultdict(set)
    comparisons = Counter(stand for pair in pairs for stand in pair)
    for left, right in pairs:
        partners[left].add(right)
        partners[right].add(left)
    return {
        stand: bool(len(partners[stand]) < 3 or comparisons[stand] < 5)
        for stand in stands
    }, partners, comparisons


def scenario_records(stands, profiles, coefficients, review_flags, partners, comparisons):
    records = []
    for stand, coefficient in zip(stands, coefficients):
        section, hours = profiles[stand]
        records.append({
            "id": stand, "section": section, "next_rehearsal_hours": hours,
            "repair_priority_probability": number(expit(coefficient)),
            "partner_stands": len(partners[stand]), "decisions_count": comparisons[stand],
            "review": review_flags[stand],
        })
    records.sort(key=lambda row: (-row["repair_priority_probability"], row["id"]))
    return records


def analyze(rows, params, profiles, stands, pairs, groups, positions, observed, threshold):
    """Fit every flip combination and re-validate on the shared holdout.

    Returns the baseline fitting artifacts plus a per-scenario audit block.
    With no doubtful ballots there is exactly one (baseline) scenario, which
    reproduces the historical single-fit numbers bit for bit.
    """
    doubtful_ids = list(getattr(params, "doubtful_observation_ids", ()) or ())
    if len(doubtful_ids) > MAX_DOUBTFUL:
        raise ValueError(f"At most {MAX_DOUBTFUL} doubtful comparisons can be investigated at once.")
    row_id_to_pos = {row["id"]: pos for pos, row in enumerate(rows)}
    missing = [identifier for identifier in doubtful_ids if identifier not in row_id_to_pos]
    if missing:
        raise ValueError(f"Unknown doubtful observation id: {', '.join(missing)}.")
    if len(set(doubtful_ids)) != len(doubtful_ids):
        raise ValueError("Doubtful observation ids must be unique.")
    doubtful_positions = [row_id_to_pos[identifier] for identifier in doubtful_ids]

    train, holdout = build_holdout(positions, pairs, groups, observed, stands)
    review_flags, partners, comparisons = _stand_review_flags(stands, pairs)
    left, right = positions[holdout].T

    scenarios = []
    baseline_records = None
    baseline_metric = None
    worst_metric = None
    all_pass = True

    # Each bit decides whether that doubtful ballot is flipped (1) or kept (0).
    for bitmask in product((0, 1), repeat=len(doubtful_ids)):
        flip_positions = [
            doubtful_positions[slot] for slot, bit in enumerate(bitmask) if bit == 1
        ]
        flipped_ids = [doubtful_ids[slot] for slot, bit in enumerate(bitmask) if bit == 1]
        scenario_observed = flipped_labels(observed, flip_positions)
        scenario_id = "baseline" if not bitmask or not any(bitmask) else "flip:" + ",".join(flipped_ids)
        entry = {
            "scenario_id": scenario_id,
            "flipped_observation_ids": flipped_ids,
            "fit_error": None,
            "holdout_pair_log_loss": None,
            "eligible": False,
            "records": [],
        }
        try:
            holdout_coefficients = fit(
                positions[train], scenario_observed[train], len(stands), params.shrinkage
            )
            holdout_prob = expit(
                holdout_coefficients[left] - holdout_coefficients[right]
            )
            metric = number(log_loss(
                scenario_observed[holdout], holdout_prob, labels=[0, 1]
            ))
            coefficients = fit(positions, scenario_observed, len(stands), params.shrinkage)
            records = scenario_records(
                stands, profiles, coefficients, review_flags, partners, comparisons
            )
        except ValueError as error:
            entry["fit_error"] = str(error)[:200]
            all_pass = False
            scenarios.append(entry)
            continue

        eligible = metric <= threshold
        entry["holdout_pair_log_loss"] = metric
        entry["eligible"] = eligible
        entry["records"] = records
        all_pass = all_pass and eligible
        worst_metric = metric if worst_metric is None else max(worst_metric, metric)
        if not flipped_ids:
            baseline_records = records
            baseline_metric = metric
        scenarios.append(entry)

    if baseline_records is None:
        raise ValueError("The baseline (unflipped) comparison model could not be fitted.")
    return {
        "train": train,
        "holdout": holdout,
        "baseline_records": baseline_records,
        "baseline_metric": baseline_metric,
        "block": {
            "doubtful_observation_ids": doubtful_ids,
            "scenario_count": len(scenarios),
            "worst_holdout_pair_log_loss": worst_metric,
            "all_scenarios_pass": all_pass,
            "threshold": threshold,
            "scenarios": scenarios,
        },
    }
