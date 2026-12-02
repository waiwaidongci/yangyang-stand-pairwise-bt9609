"""Estimate comparative priorities from repeated music-stand repair decisions."""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.domain.decision import RULE
from src.domain.numeric import number


SEED = 524


def read_profiles(rows):
    profiles = {}
    for row in rows:
        if row["left_stand"] == row["right_stand"]:
            raise ValueError("Each comparison must identify two different stands.")
        for side in ("left", "right"):
            stand = row[f"{side}_stand"]
            profile = row[f"{side}_section"], row[f"{side}_rehearsal_hours"]
            if stand in profiles and profiles[stand] != profile:
                raise ValueError(f"Conflicting rehearsal schedule or section for stand {stand}.")
            profiles[stand] = profile
    if not 5 <= len(profiles) <= 80:
        raise ValueError("Record comparisons among 5 to 80 distinct music stands.")
    return profiles


def fit(positions, observed, stand_count, shrinkage):
    if len(set(observed)) != 2:
        raise ValueError("Both left-first and right-first decisions are required in the fit.")
    left, right = positions.T

    def objective(scores):
        margin = scores[left] - scores[right]
        cost = np.sum(np.logaddexp(0.0, margin) - observed * margin)
        residual = expit(margin) - observed
        gradient = shrinkage * scores
        np.add.at(gradient, left, residual)
        np.add.at(gradient, right, -residual)
        return cost + 0.5 * shrinkage * np.sum(scores ** 2), gradient

    fit_result = minimize(objective, np.zeros(stand_count), jac=True, method="L-BFGS-B")
    if not fit_result.success:
        raise ValueError("The paired comparison model could not reach a stable optimum.")
    return fit_result.x - fit_result.x.mean()


def check_connected(pairs, stands):
    graph = defaultdict(set)
    for left, right in pairs:
        graph[left].add(right)
        graph[right].add(left)
    visited = set()
    open_nodes = [stands[0]]
    while open_nodes:
        node = open_nodes.pop()
        if node not in visited:
            visited.add(node)
            open_nodes.extend(graph[node] - visited)
    if len(visited) != len(stands):
        raise ValueError("The compared stands must form a connected ranking graph.")


def evaluate(rows, params):
    from src.domain import doubt

    rows = sorted(rows, key=lambda row: row["id"])
    profiles = read_profiles(rows)
    stands = sorted(profiles)
    index = {stand: offset for offset, stand in enumerate(stands)}
    pairs = [(r["left_stand"], r["right_stand"]) for r in rows]
    groups = [" ".join(sorted(pair)) for pair in pairs]
    if len(set(groups)) < 12:
        raise ValueError("Record at least twelve distinct unordered comparison pairs.")
    positions = np.asarray([(index[left], index[right]) for left, right in pairs])
    observed = np.asarray([r["left_first"] for r in rows])
    check_connected(pairs, stands)

    analysis = doubt.analyze(
        rows, params, profiles, stands, pairs, groups,
        positions, observed, RULE["threshold"],
    )
    train, holdout = analysis["train"], analysis["holdout"]
    records = analysis["baseline_records"]
    baseline_metric = analysis["baseline_metric"]

    # Recompute the same headline diagnostics from the shared holdout split so
    # that doubt-free runs remain byte-identical to the historical output.
    holdout_coefficients = fit(positions[train], observed[train], len(stands), params.shrinkage)
    left, right = positions[holdout].T
    holdout_prob = expit(holdout_coefficients[left] - holdout_coefficients[right])
    return {
        "metrics": {
            "holdout_pair_log_loss": baseline_metric,
            "holdout_half_probability_loss": number(-np.log(0.5)),
            "holdout_pair_accuracy": number(np.mean((holdout_prob > .5) == observed[holdout])),
        },
        "diagnostics": {
            "fit_unordered_pairs": len({groups[pos] for pos in train}),
            "holdout_unordered_pairs": len({groups[pos] for pos in holdout}),
            "holdout_decisions": len(holdout), "ranked_stands": len(stands),
            "centered_score_shrinkage": params.shrinkage,
        },
        "records": records,
        "doubt": analysis["block"],
    }
