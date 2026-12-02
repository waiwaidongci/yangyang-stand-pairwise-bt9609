"""Handoff criterion for 合唱团谱架成对修复排程."""


RULE = {"metric": 'holdout_pair_log_loss', "operator": '<=', "threshold": 0.66,
        "success_action": 'issue_music_stand_repair_queue', "fallback_action": 'repeat_sparse_stand_comparisons'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    baseline_eligible = value <= RULE["threshold"]
    doubt = result.get("doubt")
    # New repair orders are only accepted when every flip combination of the
    # doubtful ballots passes the original threshold on the shared holdout.
    doubt_pass = bool(doubt["all_scenarios_pass"]) if doubt else True
    eligible = baseline_eligible and doubt_pass
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
        "doubt": {
            "doubtful_observation_ids": doubt["doubtful_observation_ids"] if doubt else [],
            "scenario_count": doubt["scenario_count"] if doubt else 1,
            "worst_holdout_pair_log_loss": doubt["worst_holdout_pair_log_loss"] if doubt else value,
            "all_scenarios_pass": doubt_pass,
            "threshold": doubt["threshold"] if doubt else RULE["threshold"],
        },
    }
