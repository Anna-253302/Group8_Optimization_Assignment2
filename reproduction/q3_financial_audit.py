"""Audit the saved Q3 fits and measure realized financial performance."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np


TOLERANCE = 1e-5
ROOT = "Q3/stochastic/"
POST = "Q3/postprocessing/"
NOMINAL = "RN_expected_BB_soft_I_expected_N1_seed1"
RESPONSES = ("optimistic", "independent")


def read_csv(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode())))


def reconcile_solver_log(solver_log, fit):
    """Check both priorities against the printed (rounded) Gurobi summaries."""
    phases = fit["priority_results"]
    summaries = list(re.finditer(
        r"Best objective (\S+), best bound (\S+), gap ([\d.]+)%",
        solver_log,
    ))
    if len(summaries) != 2 or not np.isclose(
        phases["shortfall_ceiling_DKK"], phases["shortfall"]["incumbent_DKK"] + 1e-6,
        atol=1e-9, rtol=0,
    ):
        raise ValueError(f"{fit['run_id']}: expected two phases and the incumbent slack ceiling")
    quality = {}
    offset = 0
    for priority, summary in zip(("shortfall", "cost"), summaries):
        phase = phases[priority]
        incumbent, bound, percent_gap = map(float, summary.groups())
        data = (phase["incumbent_DKK"], phase["best_bound_DKK"])
        section = solver_log[offset:summary.start()]
        offset = summary.end()
        warnings = re.findall(r"Warning: max (?:general )?constraint violation \(([^)]+)\)", section)
        if (phase["status"] != "TIME_LIMIT" or "Time limit reached" not in section
                or not phase["solutions"] or bound > incumbent
                or not np.allclose([incumbent, bound], data, atol=1e-7, rtol=1e-10)
                or abs(percent_gap - 100 * phase["mip_gap"]) > 0.000051
                or not np.isclose(phase["mip_gap"], (incumbent - bound) / abs(incumbent),
                                  atol=1e-9, rtol=0)):
            raise ValueError(f"{fit['run_id']}: {priority} summary does not match the solver record")
        quality[priority] = max(map(float, warnings), default=None)
    return quality


def losses_and_deficits(margins, surplus, excess):
    """Margins are member costs minus the individual-contract benchmark."""
    positive = np.maximum(margins, 0)
    deficits = np.maximum(-surplus, 0)
    return {
        "expected_IR_shortfall_DKK": float(np.maximum(margins.mean(axis=0), 0).sum()),
        "mean_daily_IR_shortfall_DKK": float(positive.sum(axis=1).mean()),
        "worst_memberwise_shortfall_sum_DKK": float(positive.max(axis=0).sum()),
        "worst_household_day_shortfall_DKK": float(positive.max()),
        "mean_households_losing": float((margins > TOLERANCE).sum(axis=1).mean()),
        "mean_manager_surplus_DKK": float(surplus.mean()),
        "manager_deficit_frequency": float(np.mean(deficits > TOLERANCE)),
        "mean_manager_deficit_DKK": float(deficits.mean()),
        "mean_cap_exceedance_kWh": float(excess.mean()),
        "cap_exceedance_frequency": float(np.mean(excess > TOLERANCE)),
    }


def training_finances(archive, fit, scenarios, references, member_ids):
    run = fit["run_id"]
    costs = {int(key): float(value) for key, value in fit["in_sample_scenario_costs_DKK"].items()}
    member_rows = read_csv(archive, ROOT + "member_diagnostics_" + run + ".csv")
    bills = {(int(row["scenario"]), row["consumer_id"]): float(row["optimistic_cost_DKK"])
             for row in member_rows}
    hourly_rows = read_csv(archive, ROOT + "hourly_diagnostics_" + run + ".csv")
    hourly = np.array([[float(row[key]) for key in ("scenario", "optimistic_import_kW", "cap_kW")]
                       for row in hourly_rows])
    ids = [scenario["id"] for scenario in scenarios]
    local = np.array([[bills[sid, cid] for cid in member_ids] for sid in ids])
    outside = np.array([[references[sid][cid] for cid in member_ids] for sid in ids])
    surplus = local.sum(axis=1) - np.array([costs[sid] for sid in ids])
    excess = np.array([np.maximum(hourly[hourly[:,0] == sid, 1] - hourly[hourly[:,0] == sid, 2], 0).sum()
                       for sid in ids])
    return losses_and_deficits(local - outside, surplus, excess)


def heldout_finances(archive, name, mode, member_ids, expected_weights, profiles, references):
    from src.analysis import q3_scenario_weights

    folder = f"{POST}{name}/{mode}/"
    scenarios = read_csv(archive, folder + "scenario_metrics.csv")
    members = read_csv(archive, folder + "member_metrics.csv")
    hourly = read_csv(archive, folder + "hourly_metrics.csv")
    if q3_scenario_weights(scenarios) != expected_weights:
        raise ValueError(f"{name} / {mode}: unexpected held-out IDs or weights")

    gains = {}
    for row in members:
        sid, cid = key = row["scenario_id"], row["consumer_id"]
        gain = float(row["gain_vs_I_DKK"])
        reference = float(row["reference_cost_DKK"])
        bill = float(row["total_member_objective_DKK"])
        if (key in gains or sid not in expected_weights or cid not in member_ids
                or float(row["probability"]) != expected_weights[sid]
                or abs(reference - references[int(sid)][cid]) > TOLERANCE
                or not np.isclose(gain, reference - bill, atol=1e-9, rtol=0)
                or (row["individual_rationality"] == "True") != (gain >= -TOLERANCE)):
            raise ValueError(f"{name} / {mode}: inconsistent member data for {key}")
        gains[key] = gain
    if len(gains) != len(expected_weights) * len(member_ids):
        raise ValueError(f"{name} / {mode}: incomplete member records")

    hours_seen = set()
    for row in read_csv(archive, folder + "member_hourly_metrics.csv"):
        sid = row["scenario_id"]
        key = sid, row["consumer_id"], int(row["hour"])
        if (key in hours_seen or key not in profiles
                or float(row["probability"]) != expected_weights[sid]
                or abs(float(row["reference_load_kW"]) - profiles[key]) > 1e-9):
            raise ValueError(f"{name} / {mode}: reference profile differs at {key}")
        hours_seen.add(key)
    if len(hours_seen) != len(profiles):
        raise ValueError(f"{name} / {mode}: incomplete reference profiles")

    margins = np.array([[-gains[row["scenario_id"], cid] for cid in member_ids] for row in scenarios])
    results = losses_and_deficits(
        margins,
        np.array([float(row["manager_surplus_DKK"]) for row in scenarios]),
        np.array([float(row["capacity_exceedance_kWh"]) for row in scenarios]),
    )
    costs = sorted(float(row["total_community_objective_DKK"]) for row in scenarios)
    if len(costs) != 100 or not np.allclose([float(row["probability"]) for row in scenarios], .01):
        raise ValueError(f"{name} / {mode} must have 100 equally weighted held-out days")
    results["mean_cost_DKK"] = float(np.mean(costs))
    results["cost_CVaR95_DKK"] = float(np.mean(costs[-5:]))
    results["cap_exceedance_frequency"] = sum(row["capacity_violated"] == "True" for row in scenarios) / len(scenarios)
    results["manager_deficit_frequency"] = sum(row["manager_deficit"] == "True" for row in scenarios) / len(scenarios)
    maximum = max(hourly, key=lambda row: float(row["capacity_exceedance_kW"]))
    results["mean_congested_hours"] = sum(row["capacity_violated"] == "True" for row in hourly) / len(scenarios)
    results["maximum_capacity_exceedance_kW"] = float(maximum["capacity_exceedance_kW"])
    results["maximum_capacity_exceedance_hour"] = int(maximum["hour"])
    counts = (margins > TOLERANCE).sum(axis=0)
    results["member_ir_violation_days"] = dict(zip(member_ids, map(int, counts)))
    return results


def compare_at_common_ceiling(fits):
    """Score the three saved expected-IR N=5 incumbents at one feasible ceiling."""
    fits = sorted((fit for fit in fits if fit["in_sample_count"] == 5
                   and fit["soft_ir_mode"] == "expected"), key=lambda fit: fit["risk_weight"])
    weights = (0.0, 0.5, 1.0)
    if tuple(fit["risk_weight"] for fit in fits) != weights:
        raise ValueError("Expected the three report CVaR weights on the five common training days")
    ceiling = max(fit["priority_results"]["shortfall_ceiling_DKK"] for fit in fits)
    rows = []
    for fit in fits:
        if fit["scenarios"] != fits[0]["scenarios"] or sum(fit["ir_slacks_DKK"].values()) > ceiling + 1e-6:
            raise ValueError(f"{fit['run_id']}: incompatible draws or slack at the common ceiling")
        costs = sorted(fit["in_sample_scenario_costs_DKK"].values())
        # With five equiprobable draws, the worst 30% comprises 1.5 draws.
        tail_cost = (2 * costs[-1] + costs[-2]) / 3
        mean = float(np.mean(costs))
        rows.append({
            "fit_weight": fit["risk_weight"], "common_slack_ceiling_DKK": ceiling,
            "original_slack_ceiling_DKK": fit["priority_results"]["shortfall_ceiling_DKK"],
            "training_mean_cost_DKK": mean, "training_CVaR70_DKK": tail_cost,
            **{f"objective_at_weight_{w:g}_DKK": mean + w * tail_cost for w in weights},
        })
    return rows


def write_tables(directory, fits, run_trace, common_ceiling):
    """Write the auditable rows used to extend the Q3 report tables."""
    directory.mkdir(parents=True, exist_ok=True)
    solver, fitted, ir = [], [], []
    for name, result in fits.items():
        trace = run_trace[name]
        phases = trace["priority_results"]
        for priority in ("shortfall", "cost"):
            solver.append({"case": name, "training_scenarios": trace["in_sample_count"],
                           "priority": priority, **phases[priority],
                           "slack_ceiling_DKK": phases["shortfall_ceiling_DKK"],
                           "max_constraint_violation_warning": trace["log_constraint_warnings"][priority]})
        fitted.append({"case": name, "training_scenarios": trace["in_sample_count"],
                       "fitted_mean_cost_DKK": trace["fitted_mean_cost_DKK"], **result["training"]})
        for response in RESPONSES:
            for member, days in result[response]["member_ir_violation_days"].items():
                ir.append({"case": name, "response": response, "member": member,
                           "test_days": 100, "violation_days": days, "violation_frequency": days / 100})
    for file, rows in (("solver_priorities.csv", solver), ("fitted_performance.csv", fitted),
                       ("member_ir_frequencies.csv", ir), ("common_ceiling_saved_candidates.csv", common_ceiling)):
        with (directory / file).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def validate_nominal(archive, community, Individual, PricingModel):
    """Project the saved full-size nominal solution into the Q2 model."""
    source = archive.read(ROOT + NOMINAL + ".sol").decode()
    saved = {line.split()[0]: float(line.split()[1]) for line in source.splitlines()
             if line.strip() and not line.startswith("#")}
    outside = Individual(community)
    problem = PricingModel(community, model_type="DP", budget_balance=True, reduce_kkt=True).build()
    model = problem.model
    slacks = model.addVars(community.member_ids, lb=0, name="ir_slack")
    for cid in community.member_ids:
        model.addConstr(problem.follower_dual_objectives[cid] <= outside[cid].objective_DKK + slacks[cid])
    model.update()

    def scenario_name(name):
        grid = {"internal_price[": "price[", "community_import[": "import_s0[",
                "community_export[": "export_s0[", "community_exceedance[": "exceed_s0[",
                "bb_cap_exceeded[": "bb_cap_active_s0["}
        if name.startswith(("ir_slack[",)):
            return name
        for q2_prefix, q3_prefix in grid.items():
            if name.startswith(q2_prefix):
                return name.replace(q2_prefix, q3_prefix, 1)
        if name.startswith("kkt_"):
            cid = next(cid for cid in sorted(problem.blocks, key=len, reverse=True)
                       if name.startswith(f"kkt_{cid}_"))
            row = name.removeprefix(f"kkt_{cid}_").replace("_physical_import_limit[", "_physical_import[")
            row = row.replace("_physical_export_limit[", "_physical_export[")
            return f"kkt_s0_{cid}_s0_{row}"
        return "s0_" + name

    def violation(residual, sense):
        return abs(residual) if sense == "=" else max(0, residual if sense == "<" else -residual)

    try:
        variables, rows = model.getVars(), model.getConstrs()
        values = np.array([saved[scenario_name(var.VarName)] for var in variables])
        residuals = model.getA() @ values - np.array(model.getAttr("RHS", rows))
        linear_error = max(violation(r, row.Sense) for r, row in zip(residuals, rows))
        bound_error = max(max(var.LB-x, x-var.UB, 0) for var, x in zip(variables, values))
        integer_error = max(abs(x - round(x)) for var, x in zip(variables, values) if var.VType == "B")

        def at(expression):
            return expression.getConstant() + sum(
                expression.getCoeff(i) * values[expression.getVar(i).index]
                for i in range(expression.size())
            )

        indicators = (model.getGenConstrIndicator(g) for g in model.getGenConstrs())
        indicator_error = max(violation(at(lhs)-rhs, sense) for var, flag, lhs, sense, rhs in indicators
                              if round(values[var.index]) == flag)
        sos_error = max(min(abs(values[var.index]) for var in model.getSOS(sos)[1])
                        for sos in model.getSOSs())
        prior = json.loads(archive.read(ROOT+NOMINAL+".json"))
        cost = float(at(model.getObjective()))
        errors = (linear_error, bound_error, integer_error, indicator_error, sos_error,
                  abs(cost - prior["in_sample_expected_cost_DKK"]))
        if max(errors) > TOLERANCE:
            raise RuntimeError(f"Nominal Q2 projection residuals exceed tolerance: {errors}")
        return {
            "projected_cost_DKK": cost,
            "projected_shortfall_DKK": float(sum(values[var.index] for var in slacks.values())),
            "max_linear_error": linear_error, "max_bound_error": bound_error,
            "max_integer_error": integer_error, "max_indicator_error": indicator_error,
            "max_sos_error": sos_error,
        }
    finally:
        model.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--results-zip", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("q3_financial_audit.json"))
    parser.add_argument("--figure-directory", type=Path)
    parser.add_argument("--tables-directory", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository.resolve()))
    from main import _q3_warm_start_identity, load_community, prepare_q3_scenarios, calculate_q3_reference_costs
    from src.model import CommunityModel, solve_individual_contracts

    c = load_community("base", day="d1")
    heldout = prepare_q3_scenarios(c, n=100, seed=999)
    heldout_inputs = [{key: sample[key] for key in ("id", "probability", "theta")} for sample in heldout]
    weights = {str(day["id"]): day["probability"] for day in heldout}
    profiles = {
        (str(day["id"]), member.consumer_id, hour): load
        for day in heldout for member in day["members"]
        for hour, load in enumerate(member.reference_load, start=1)
    }
    heldout_references = calculate_q3_reference_costs(c, heldout)
    theta = np.array([list(sample["theta"]["profile"].values()) for sample in heldout])
    energy_error = max(abs(sum(member.reference_load) - member.min_daily_energy_kWh)
                       for sample in heldout for member in sample["members"])
    if np.min(theta) < .8 or np.max(theta) > 1.2 or energy_error > TOLERANCE:
        raise RuntimeError("The regenerated held-out scenarios failed validation")
    with ZipFile(args.results_zip) as archive:
        metadata = json.loads(archive.read(POST + "evaluation_metadata_both.json"))
        if (metadata["scenario_identity"] != _q3_warm_start_identity(c, heldout, 100, 999)
                or metadata["ir_benchmark"] != "I" or len(metadata["sources"]) != 7):
            raise ValueError("Expected the seven report fits on the shared seed-999 Model I replay")
        saved_fits = []
        fits = {}
        run_trace = {}
        count_study_samples = {}
        for name, location in metadata["sources"].items():
            record_path = ROOT + Path(location).name
            fit = json.loads(archive.read(record_path))
            saved_fits.append(fit)
            scenarios = prepare_q3_scenarios(c, n=fit["in_sample_count"], seed=fit["in_sample_seed"])
            training_inputs = [{key: sample[key] for key in ("id", "probability", "theta")} for sample in scenarios]
            if heldout_inputs != fit["out_of_sample_scenarios"]:
                raise RuntimeError(f"Held-out draws differ for {name}")
            if training_inputs != fit["scenarios"]:
                raise RuntimeError(f"Training draws differ for {name}")
            if fit["prices_DKK_per_kWh"] != metadata["prices_DKK_per_kWh"][name]:
                raise RuntimeError(f"Held-out prices differ for {name}")

            solution_path = ROOT + fit["run_id"] + ".sol"
            solution_digest = fit.get("solution_file_sha256")
            if hashlib.sha256(archive.read(solution_path)).hexdigest() != solution_digest:
                raise RuntimeError(f"Saved solver solution differs for {name}")
            log_path = ROOT + fit["run_id"] + ".log"
            solver_log = archive.read(log_path).decode()
            log_quality = reconcile_solver_log(solver_log, fit)
            model_size = re.search(r"Optimize a model with (\d+) rows, (\d+) columns", solver_log)
            warm_start = fit.get("warm_start", {})
            start_source = warm_start.get("source_solution")
            run_trace[name] = {
                "training_record": record_path,
                "solver_log": log_path,
                "saved_solution": solution_path,
                "solution_sha256": solution_digest,
                "heldout_results_prefix": f"{POST}{name}/",
                "in_sample_count": fit["in_sample_count"],
                "in_sample_seed": fit["in_sample_seed"],
                "training_sample_sha256": fit["warm_start_identity"]["scenario_data_sha256"],
                "fitted_mean_cost_DKK": fit["in_sample_expected_cost_DKK"],
                "stage_1_rows": int(model_size[1]) if model_size else None,
                "variables_before_presolve": int(model_size[2]) if model_size else None,
                "warm_start_used": warm_start.get("accepted", False),
                "warm_start_filename": Path(start_source).name if start_source else None,
                "priority_results": fit["priority_results"],
                "log_constraint_warnings": log_quality,
                "max_follower_cost_error_DKK": fit["maximum_follower_cost_error_DKK"],
                "max_duality_error_DKK": fit["maximum_duality_error_DKK"],
                "reconstructed_budget_residual_DKK": fit["reconstructed_expected_manager_surplus_DKK"],
            }
            if fit["risk_weight"] == 0 and fit["soft_ir_mode"] == "expected" and len(scenarios) > 1:
                count_study_samples[len(scenarios)] = [(item["id"], item["theta"]) for item in scenarios]

            references = calculate_q3_reference_costs(c, scenarios)
            fits[name] = {"training": training_finances(archive, fit, scenarios, references, c.member_ids),
                          **{mode: heldout_finances(archive, name, mode, c.member_ids,
                                                   weights, profiles, heldout_references)
                             for mode in RESPONSES}}
        sizes = sorted(count_study_samples)
        for smaller, larger in zip(sizes, sizes[1:]):
            if count_study_samples[larger][:smaller] != count_study_samples[smaller]:
                raise RuntimeError(f"Training draws at N={smaller} are not a prefix of N={larger}")
        projection = validate_nominal(archive, c, solve_individual_contracts, CommunityModel)
        common_ceiling = compare_at_common_ceiling(saved_fits)
        if args.figure_directory:
            from tempfile import TemporaryDirectory
            from main import run_q3_report_plots

            with TemporaryDirectory() as temporary:
                tables = (
                    name for name in archive.namelist()
                    if name.startswith(POST)
                    and name.endswith(("/scenario_metrics.csv", "/member_metrics.csv",
                                       "/evaluation_metadata_both.json"))
                )
                for name in tables:
                    relative = Path(name)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"Invalid archive path: {name}")
                    target = Path(temporary) / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(name))
                run_q3_report_plots(temporary, args.figure_directory)
    args.output.write_text(json.dumps({
        "heldout_sample": {"profile_exponent_min": float(theta.min()), "profile_exponent_max": float(theta.max()),
                           "profile_exponent_mean": float(theta.mean()), "max_daily_energy_error_kWh": float(energy_error)},
        "nominal_Q2_projection": projection, "fit_metrics": fits,
        "nested_training_sizes": sizes, "run_trace": run_trace,
        "common_ceiling_saved_candidates": common_ceiling,
    }, indent=2) + "\n")
    if args.tables_directory:
        write_tables(args.tables_directory, fits, run_trace, common_ceiling)


if __name__ == "__main__":
    main()
