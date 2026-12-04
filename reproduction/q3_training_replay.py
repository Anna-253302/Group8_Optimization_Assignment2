"""Replay the four main Q3 price vectors on their common five training draws."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--results-zip", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("q3_training_replay.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository.resolve()))
    from main import load_community, prepare_q3_scenarios
    from src.analysis import evaluate_fixed_prices_under_uncertainty

    community = load_community("base", day="d1")
    training = prepare_q3_scenarios(community, n=5, seed=1)
    source = "Q3/postprocessing/evaluation_metadata_both.json"
    with ZipFile(args.results_zip) as archive:
        prices = json.loads(archive.read(source))["prices_DKK_per_kWh"]
    fits = (
        "Deterministic_DP",
        "RN_expected_BB_soft_I_expected_N5_seed1",
        "RN_expected_BB_CVaR_a0p7_lambda0p5_soft_I_expected_N5_seed1",
        "RN_expected_BB_soft_I_scenario_N5_seed1",
    )
    metrics = (
        "expected_community_objective_DKK",
        "expected_capacity_exceedance_kWh",
        "probability_of_capacity_exceedance",
    )
    results = {}
    for name in fits:
        replay = evaluate_fixed_prices_under_uncertainty(
            community, np.asarray(prices[name]), training,
            response_mode="both", optimal_face_tolerance_DKK=1e-6,
        )
        results[name] = {
            mode: {metric: replay["responses"][mode][metric] for metric in metrics}
            for mode in ("optimistic", "independent")
        }
        for mode, summary in results[name].items():
            community_days = [day["responses"][mode]["community"] for day in replay["scenarios"]]
            costs = [day["total_objective_DKK"] for day in community_days]
            summary["cost_range_DKK"] = [min(costs), max(costs)]
            summary["mean_congested_hours"] = float(np.mean([day["congested_hours"] for day in community_days]))
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
