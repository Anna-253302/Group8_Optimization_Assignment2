"""Assignment 2: load inputs, run named experiments, analyse and save results.

Examples:
    python main.py --model all --day d1
    python main.py --model all --day d1 --settlement
    python main.py --model DP --day d1
    python main.py --day d1 --sensitivity both --reference-diagnostics

R, I and C use the shared parametrized model in src/model.py. Experiment
configurations and runners stay here, following Assignment 1. Quantities,
settlement and exports are handled by src/analysis.py; figures by plotting.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import fields, is_dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src.data_loader import (load_community, list_communities, with_contract, with_preference_scenario)
from src.model import (
    CommunityModel, StochasticPricingModel, follower_exchange_ranges, reference_exceedance_range,
    solve_community, solve_fixed_price_member, solve_individual_contracts, solve_ir_priorities,
)
from src.analysis import (
    analyse_reference,
    analyse_individual_contracts,
    analyse_centralized_contract,
    validate_reference,
    print_three_model_comparison,
    analyse_settlement,
    print_settlement,
    export_settlement,
    analyse_contract_sensitivity,
    export_contract_sensitivity,
    analyse_dp,
    validate_dp_responses, dp_study_row, export_dp_study,
    load_dp_report_data,
    export_dp_analysis,
    evaluate_fixed_prices_under_uncertainty,
    calculate_q3_reference_costs,
    q3_mean_member_losses,
    q3_scenario_weights,
)
from src.plotting import (plot_feeder_import, plot_settlement, plot_contract_sensitivity,
                          plot_dp_contract_study, plot_dp_member_comparison, plot_dp_response_ranges,
                          plot_dp_price_dispatch)
from src import scenario_generation as sg


RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Named experiments: changing a value does not change the provided input files.
CONTRACT_STUDIES = {
    "discount": {
        "values": [0, .1, .2, .3, .4, .5, .6, .7, .75, .8, .9, 1],
        "parameter": "discount",
        "base_attribute": "tariff_discount_ratio",
    },
    "cap": {
        "values": [.8, 1, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2, 2.5, 3, 4, 6, 8],
        "parameter": "cap_factor",
        "base_attribute": "capacity_limit_daily_energy_factor",
    },
}

Q3_REPORT_CASES = {
    "Nominal": "Deterministic_DP",
    "Risk-neutral": "RN_expected_BB_soft_I_expected_N5_seed1",
    "CVaR": "RN_expected_BB_CVaR_a0p7_lambda0p5_soft_I_expected_N5_seed1",
    "Scenario-wise IR": "RN_expected_BB_soft_I_scenario_N5_seed1",
}


def run_base_case(
    community, output_dir, *, model="all", settlement=False,
    reference_diagnostics=False, verbose=False,
):
    """Solve the selected base models and save Q1 figures and settlement tables.

    community is the loaded CommunityData; output_dir is a results directory.
    model selects R/I/C, both (R+I), all or none. Settlement needs all three
    benchmarks. Return a dictionary of solved results for reuse; costs are DKK,
    powers kW and daily energies kWh (one-hour intervals).
    """
    selections = {
        "R": ("R",), "I": ("I",), "C": ("C",),
        "both": ("R", "I"), "all": ("R", "I", "C"), "none": (),
    }
    if model not in selections:
        raise ValueError(f"Unknown model selection: {model}")
    if settlement and model != "all":
        raise ValueError("Settlement requires all three member benchmarks")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results, metrics = {}, {}
    titles = {"R": "REFERENCE", "I": "INDIVIDUAL CONTRACTS",
              "C": "CENTRALIZED COMMUNITY CONTRACT"}
    for kind in selections[model]:
        print("\n" + "=" * 60)
        print(f"MODEL {kind} - {titles[kind]}")
        print("=" * 60)
        result = solve_community(community, model_type=kind, verbose=verbose)
        results[kind] = result
        if kind == "R":
            metric = analyse_reference(community, result)
            diagnostic = None
            if reference_diagnostics:
                diagnostic = reference_exceedance_range(community)
                (output_dir / "reference_exceedance_diagnostic.json").write_text(
                    json.dumps(diagnostic, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
            validate_reference(community, metric, exceedance_range=diagnostic)
            print(f"Total objective: {metric.total_objective_DKK:.2f} DKK")
            print(f"Daily gross import: {metric.daily_import_kWh:.2f} kWh")
            print(f"Peak feeder import: {metric.peak_import_kW:.2f} kW")
        elif kind == "I":
            metric = analyse_individual_contracts(community, result)
            print(f"Total objective: {metric.feeder.total_objective_DKK:.2f} DKK")
            print(f"Daily gross import: {metric.feeder.daily_import_kWh:.2f} kWh")
            print(f"Peak feeder import: {metric.feeder.peak_import_kW:.2f} kW")
            print(f"Individual exceedance: {metric.individual_exceedance_kWh:.2f} kWh")
            print(f"Individual penalties: {metric.individual_penalty_DKK:.2f} DKK")
        else:
            metric = analyse_centralized_contract(community, result)
            print(f"Total objective: {result.objective_DKK:.2f} DKK")
            print(f"Daily community import: {sum(result.community_import_kW):.2f} kWh")
            print(f"Daily community export: {sum(result.community_export_kW):.2f} kWh")
            print(f"Peak community import: {max(result.community_import_kW):.2f} kW")
            print(f"Community exceedance: {sum(result.community_exceedance_kW):.2f} kWh")
            print(f"Congested hours: {sum(result.community_exceedance_kW > 1e-6)}")
        metrics[kind] = metric
    if all(kind in metrics for kind in ("R", "I", "C")):
        print_three_model_comparison(metrics["R"], metrics["I"], metrics["C"])
    if settlement:
        payments = analyse_settlement(community, results["R"], results["I"], results["C"])
        print_settlement(payments)
        export_settlement(payments, output_dir)
        plot_settlement(payments, output_dir)
    if results:
        plot_feeder_import(community, results, output_dir)
        print(f"\nFigure saved to: {output_dir}")
    return results


def run_dp_cap_only(community, output_dir, *, verbose=False, budget_balance=False,
                    individual_rationality=False, price_bound_extension: float = 0.0):
    """Solve each of DP/R/I/C once and report the deterministic Q2 experiment.

    output_dir is the DP directory; Q1 runners and their exports
    are separate. IR optionally adds participation constraints against Model I to BB.
    """
    started = time.perf_counter()
    price_bound_extension = float(price_bound_extension)
    if not np.isfinite(price_bound_extension) or price_bound_extension < 0:
        raise ValueError('Price bound extension must be finite and non-negative')
    if individual_rationality and not budget_balance:
        raise ValueError('Individual rationality requires Budget Balance')
    results = {}
    variant = 'Budget Balance' if budget_balance else 'Cap Only'
    if individual_rationality:
        variant += ' + Individual Rationality'
    for kind in ('R', 'I', 'C', 'DP'):
        print(f'\nSolving Model {kind} for DP {variant}...', flush=True)
        options = {'budget_balance': True} if kind == 'DP' and budget_balance else {}
        if kind == 'DP':
            options['price_bound_extension'] = price_bound_extension
        if kind == 'DP' and individual_rationality:
            options.update(individual_rationality=True, reference_costs_DKK={
                cid: result.objective_DKK for cid, result in results['I'].items()})
        results[kind] = solve_community(community, model_type=kind, verbose=verbose, **options)
    analysis = analyse_dp(community, results['R'], results['I'], results['C'], results['DP'])
    output_path = export_dp_analysis(analysis, output_dir)

    s = analysis.summary
    print(f'\nQ2 - DYNAMIC PRICING, {variant.upper()}')
    for kind, cost in s['objectives_DKK'].items():
        print(f'Model {kind:>2} community cost: {cost:.6f} DKK')
    solution = 'optimal within solver tolerance' if s['dp_proven_optimal'] else 'feasible incumbent; optimality not proven'
    gap = 'unavailable' if s['mip_gap'] is None else f"{s['mip_gap']:.6%}"
    print(f"DP solution: {solution}; status={s['solver_status_name']} ({s['solver_status']}), gap={gap}")
    print(f"DP minus C cost: {s['efficiency_loss_DKK']:.9f} DKK; "
          f"equal within {s['tolerance']:g} DKK: {s['objectives_equal_within_tolerance']}")
    print(f"DP import/export: {s['daily_import_kWh']:.3f} / {s['daily_export_kWh']:.3f} kWh; "
          f"peak import: {s['peak_import_kW']:.3f} kW")
    print(f"DP cap exceedance: {s['exceedance_kWh']:.3f} kWh in {s['congested_hours']} hours")
    print(f"DP/C absolute price difference: max {s['max_absolute_price_difference_DKK_per_kWh']:.6f}, "
          f"mean {s['mean_absolute_price_difference_DKK_per_kWh']:.6f} DKK/kWh")
    print(f"Member payments: {s['total_payments_DKK']:.6f} DKK; external grid bill: {s['external_bill_DKK']:.6f} DKK")
    requirement = 'enforced' if budget_balance else 'diagnostic'
    print(f"Manager surplus: {s['manager_surplus_DKK']:.6f} DKK; budget balanced: {s['manager_budget_balanced']} ({requirement})")
    print('Members worse off vs R:', ', '.join(s['worse_off_vs_R']) or 'none')
    if individual_rationality:
        print('Individual rationality against Model I: enforced and validated for all members')
    print('Members worse off vs I:', ', '.join(s['worse_off_vs_I']) or 'none')
    print(f"Accounting residual: {s['accounting_identity_residual_DKK']:.3g} DKK; validation: PASS")
    print(f'DP results saved to {output_path} ({time.perf_counter() - started:.1f} s)')
    return analysis


def diagnose_bb_ir_feasibility(community, reference_results, *, price_bound_extension: float = 0.0):
    """Check the unchanged BB + IR constraints; print results without exporting.

    The objective/search overrides apply only to this disposable diagnostic
    model. Financial checks use actual prices and schedules, not KKT dual bills.
    """
    reference_costs = {cid: result.objective_DKK for cid, result in reference_results.items()}
    optimization = CommunityModel(
        community, model_type='DP', budget_balance=True, individual_rationality=True,
        reference_costs_DKK=reference_costs, verbose=True,
        price_bound_extension=price_bound_extension)
    model = optimization.model
    try:
        optimization.build()
        model.update()
        original_objective = model.getObjective()
        # Diagnostic-only override: the standard community objective is unchanged.
        model.setObjective(0.0, GRB.MINIMIZE)
        model.Params.TimeLimit = 300
        model.Params.MIPFocus = 1
        model.Params.SolutionLimit = 1
        model.Params.OutputFlag = 1
        model.optimize()
        names = {GRB.OPTIMAL: 'OPTIMAL', GRB.INFEASIBLE: 'INFEASIBLE',
                 GRB.TIME_LIMIT: 'TIME_LIMIT', GRB.SOLUTION_LIMIT: 'SOLUTION_LIMIT',
                 GRB.INTERRUPTED: 'INTERRUPTED', GRB.INF_OR_UNBD: 'INF_OR_UNBD'}
        report = dict(solver_status=model.Status,
                      solver_status_name=names.get(model.Status, f'STATUS_{model.Status}'),
                      solution_count=model.SolCount, runtime_seconds=model.Runtime)
        print('\n=== DP + BB + IR FEASIBILITY DIAGNOSTIC ===')
        print(f"Solver status: {report['solver_status_name']} ({model.Status})")
        print(f'Feasible solutions found: {model.SolCount}')
        print(f'Runtime [s]: {model.Runtime:.3f}')
        if model.SolCount > 0:
            tolerance = 1e-5  # Absolute DKK/kW tolerances; one-hour intervals.
            payments, local_cost, violations = 0.0, 0.0, {}
            for cid, block in optimization.blocks.items():
                payment = sum(optimization.internal_prices[t].X * block.net_exchange[t].getValue()
                              for t in optimization.T)
                local = block.physical_cost.getValue() + block.disutility_cost.getValue()
                payments += payment
                local_cost += local
                violations[cid] = max(0.0, payment + local - reference_costs[cid])
            actual_cost = original_objective.getValue()  # Diagnostic ObjVal is zero.
            external = (optimization.objective_components['procurement'].getValue()
                        + optimization.objective_components['penalty'].getValue())
            bb_residual = payments - external
            objective_residual = actual_cost - external - local_cost
            maximum_ir = max(violations.values(), default=0.0)
            violating = [cid for cid, value in violations.items() if value > tolerance]
            passed = bool(np.all(np.isfinite([actual_cost, external, payments, local_cost,
                                             *violations.values()]))
                          and abs(bb_residual) <= tolerance and maximum_ir <= tolerance
                          and abs(objective_residual) <= tolerance)
            report.update(actual_community_cost_DKK=actual_cost, external_bill_DKK=external,
                          total_payments_DKK=payments, bb_residual_DKK=bb_residual,
                          objective_residual_DKK=objective_residual,
                          maximum_ir_violation_DKK=maximum_ir,
                          sum_ir_violations_DKK=sum(violations.values()),
                          violating_member_count=len(violating), violating_members=violating,
                          validation_passed=passed)
            print(f'Actual community cost [DKK]: {actual_cost:.9f}')
            print(f'BB residual [DKK]: {bb_residual:.9g}')
            print(f'Maximum / sum of positive IR violations [DKK]: {maximum_ir:.9g} / {sum(violations.values()):.9g}')
            print(f'IR-violating members: {len(violating)}; IDs: {", ".join(violating) or "none"}')
            print(f'Community objective reconstruction residual [DKK]: {objective_residual:.9g}')
            report['feasibility_conclusion'] = 'validated feasible' if passed else 'candidate failed validation'
        elif model.Status == GRB.INFEASIBLE:
            report['feasibility_conclusion'] = 'proven infeasible within solver tolerances'
        else:
            report['feasibility_conclusion'] = 'unresolved; no incumbent, infeasibility not proven'
        print(f"Feasibility conclusion: {report['feasibility_conclusion']}")
        if model.SolCount > 0 and not report['validation_passed']:
            raise ValueError('Feasibility candidate failed independent BB/IR/cost validation')
        return report
    finally:
        model.dispose()


def diagnose_bb_ir_slacks(community, reference_results, *, price_bound_extension: float = 0.0,
                         bb_warm_start: bool = False, output_dir=None, time_limit=300):
    """Minimize IR violations, then cost, optionally starting from a BB incumbent.

    Warm mode solves BB first, then adds IR slacks to the SAME model. All old
    primal, dual and binary values become starts, never fixed bounds. Each
    priority uses the supplied time limit. Optional output_dir retains logs, full .sol
    checkpoints and a JSON diagnosis; ordinary Q1/Q2 result files are untouched.
    """
    reference_costs = {cid: float(result.objective_DKK) for cid, result in reference_results.items()}
    if set(reference_costs) != set(community.member_ids):
        raise ValueError('Reference costs must match all community members')
    if not all(np.isfinite(value) for value in reference_costs.values()):
        raise ValueError('Model I reference costs must be finite')
    optimization = CommunityModel(
        community, model_type='DP', budget_balance=True, individual_rationality=False,
        verbose=True, price_bound_extension=price_bound_extension, reduce_kkt=True)
    model = optimization.model
    directory = Path(output_dir) if output_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)

    def save_report(report):
        if directory is not None:
            (directory / 'diagnosis.json').write_text(
                json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        return report

    try:
        optimization.build()
        model.update()
        original_objective = model.getObjective()
        member_ids = list(optimization.blocks)
        seed_report, start_values, start_slacks = None, [], {}
        if bb_warm_start:
            if directory is not None:
                model.Params.LogFile = str(directory / 'bb.log')
            model.Params.TimeLimit = time_limit
            print('\n=== STAGE 1: FIND A BUDGET-BALANCED START ===')
            model.optimize()
            seed_report = dict(solver_status=int(model.Status), solution_count=int(model.SolCount),
                               runtime_seconds=float(model.Runtime))
            if model.SolCount == 0:
                conclusion = 'unresolved; no BB incumbent available for the warm start'
                print(conclusion)
                return save_report(dict(bb_seed=seed_report, feasibility_conclusion=conclusion))
            tolerance = 1e-5
            payments, dual_residuals = 0.0, []
            for cid, block in optimization.blocks.items():
                payment = sum(optimization.internal_prices[t].X * block.net_exchange[t].getValue()
                              for t in optimization.T)
                bill = payment + block.physical_cost.getValue() + block.disutility_cost.getValue()
                dual_bill = optimization.follower_dual_objectives[cid].getValue()
                dual_residuals.append(abs(bill - dual_bill))
                # Cover either representation; a tiny reserve prevents rounding rejection.
                start_slacks[cid] = max(0.0, bill - reference_costs[cid],
                                        dual_bill - reference_costs[cid]) + 1e-8
                payments += payment
            imp = np.array([optimization.community_import[t].X for t in optimization.T])
            exp = np.array([optimization.community_export[t].X for t in optimization.T])
            excess = np.array([optimization.exceedance[t].X for t in optimization.T])
            external = (optimization.objective_components['procurement'].getValue()
                        + optimization.objective_components['penalty'].getValue())
            residuals = [abs(payments - external), max(dual_residuals),
                         float(np.max(np.minimum(imp, exp))),
                         float(np.max(abs(excess - np.maximum(
                             imp - np.asarray(community.contract.capacity_limit_kW), 0.0))))]
            valid = bool(np.all(np.isfinite([model.ObjVal, *start_slacks.values(), *residuals]))
                         and max(residuals) <= tolerance)
            seed_report.update(community_cost_DKK=float(model.ObjVal),
                               total_ir_slack_start_DKK=sum(start_slacks.values()),
                               bb_residual_DKK=payments - external,
                               maximum_duality_residual_DKK=max(dual_residuals),
                               validation_passed=valid)
            if not valid:
                save_report(dict(bb_seed=seed_report, feasibility_conclusion='BB start failed validation'))
                raise ValueError('BB start failed payment/duality/meter validation')
            start_values = [(var, float(var.X)) for var in model.getVars()]
            if directory is not None:
                model.write(str(directory / 'bb_start.sol'))
            print(f'BB start: community cost {model.ObjVal:.6f} DKK; '
                  f'total IR slack {sum(start_slacks.values()):.6f} DKK')
        slacks = model.addVars(member_ids, lb=0.0, name='ir_slack')
        for cid in member_ids:
            model.addConstr(optimization.follower_dual_objectives[cid]
                            <= reference_costs[cid] + slacks[cid], name=f'ir_relaxed_{cid}')
        if bb_warm_start:
            model.update()
            for var, value in start_values:
                var.Start = value
            for cid in member_ids:
                slacks[cid].Start = start_slacks[cid]
            if directory is not None:
                model.Params.LogFile = str(directory / 'ir_slack.log')
            print('\n=== STAGE 2: MINIMIZE IR SLACK FROM THE BB START ===')
        model.Params.MIPFocus = 1
        model.Params.OutputFlag = 1
        priorities = solve_ir_priorities(model, slacks, original_objective, time_limit)
        names = {GRB.OPTIMAL: 'OPTIMAL', GRB.INFEASIBLE: 'INFEASIBLE',
                 GRB.TIME_LIMIT: 'TIME_LIMIT', GRB.SOLUTION_LIMIT: 'SOLUTION_LIMIT',
                 GRB.INTERRUPTED: 'INTERRUPTED', GRB.INF_OR_UNBD: 'INF_OR_UNBD',
                 GRB.UNBOUNDED: 'UNBOUNDED'}
        primary = priorities['shortfall']
        bound = primary['best_bound_DKK']
        report = dict(solver_status=model.Status,
                      solver_status_name=names.get(model.Status, f'STATUS_{model.Status}'),
                      solution_count=model.SolCount, runtime_seconds=model.Runtime,
                      best_bound_DKK=bound, ir_benchmark='I', priority_results=priorities)
        if bb_warm_start:
            report['bb_seed'] = seed_report
        print('\n=== DP + BB IR-SLACK DIAGNOSTIC ===')
        print(f"Solver status: {report['solver_status_name']} ({model.Status})")
        print(f'Runtime [s]: {model.Runtime:.3f}')
        print(f'SolCount: {model.SolCount}')
        print(f'Best bound [DKK]: {bound if bound is not None else "unavailable"}')
        if model.SolCount > 0:
            tolerance = 1e-5  # Absolute DKK tolerance, with one-hour intervals.
            rows, payments, local_cost, dual_residuals = [], 0.0, 0.0, []
            for cid, block in optimization.blocks.items():
                payment = sum(optimization.internal_prices[t].X * block.net_exchange[t].getValue()
                              for t in optimization.T)
                local = block.physical_cost.getValue() + block.disutility_cost.getValue()
                settled = payment + local
                dual_residuals.append(abs(settled - optimization.follower_dual_objectives[cid].getValue()))
                rows.append(dict(consumer_id=cid, reference_cost_DKK=reference_costs[cid],
                                 settled_cost_DKK=settled,
                                 ir_violation_DKK=max(0.0, settled - reference_costs[cid]),
                                 slack_DKK=float(slacks[cid].X)))
                payments += payment
                local_cost += local
            rows.sort(key=lambda row: row['ir_violation_DKK'], reverse=True)
            best_slack = primary['incumbent_DKK']
            total_slack = sum(row['slack_DKK'] for row in rows)
            actual_violation = sum(row['ir_violation_DKK'] for row in rows)
            maximum_ir = max((row['ir_violation_DKK'] for row in rows), default=0.0)
            external = (optimization.objective_components['procurement'].getValue()
                        + optimization.objective_components['penalty'].getValue())
            actual_cost = original_objective.getValue()
            bb_residual = payments - external
            cost_residual = actual_cost - external - local_cost
            slack_residual = actual_violation - total_slack
            gap = primary['mip_gap']
            passed = bool(np.all(np.isfinite([best_slack, actual_cost, external, payments, local_cost,
                                             *(value for row in rows for key, value in row.items()
                                               if key != 'consumer_id')]))
                          and all(row['slack_DKK'] >= -tolerance
                                  and row['ir_violation_DKK'] <= row['slack_DKK'] + tolerance
                                  for row in rows)
                                  and total_slack <= priorities['shortfall_ceiling_DKK'] + tolerance
                          and max(dual_residuals) <= tolerance
                          and abs(bb_residual) <= tolerance and abs(cost_residual) <= tolerance)
            report.update(best_total_ir_slack_DKK=best_slack,
                          mip_gap=gap,
                          actual_community_cost_DKK=actual_cost, external_bill_DKK=external,
                          total_payments_DKK=payments, bb_residual_DKK=bb_residual,
                          maximum_ir_violation_DKK=maximum_ir,
                          actual_total_ir_violation_DKK=actual_violation,
                          slack_reconstruction_residual_DKK=slack_residual,
                          maximum_duality_residual_DKK=max(dual_residuals),
                          objective_residual_DKK=cost_residual,
                          violating_member_count=sum(row['ir_violation_DKK'] > tolerance for row in rows),
                          members=rows, validation_passed=passed)
            print(f'Best total IR slack [DKK]: {best_slack:.9f}')
            print(f'IR priority MIP gap: {gap:.6%}' if gap is not None else 'IR priority MIP gap: unavailable')
            print(f'Actual community cost [DKK]: {actual_cost:.9f}')
            print(f'BB residual [DKK]: {bb_residual:.9g}')
            print(f'Maximum / total actual IR violation [DKK]: {maximum_ir:.9g} / {actual_violation:.9g}')
            print(f'Actual violation minus total slack [DKK]: {slack_residual:.9g}')
            print(f'Community-cost reconstruction residual [DKK]: {cost_residual:.9g}')
            print(f'{"Member":<16} {"I cost":>12} {"DP cost":>12} {"IR violation":>14} {"IR slack":>12}  [DKK]')
            for row in rows:
                print(f"{row['consumer_id']:<16} {row['reference_cost_DKK']:>12.6f} "
                      f"{row['settled_cost_DKK']:>12.6f} {row['ir_violation_DKK']:>14.6f} "
                      f"{row['slack_DKK']:>12.6f}")
            print(f'Validation: {"PASS" if passed else "FAIL"}')
            if not passed:
                conclusion = 'candidate failed independent validation; no validated feasibility conclusion'
            elif actual_violation <= tolerance:
                conclusion = 'BB + IR is feasible within numerical tolerances'
            elif bound is not None and bound > tolerance:
                conclusion = 'positive lower bound rules out zero total IR slack under the current assumptions'
            else:
                conclusion = 'positive-slack incumbent is only an upper bound; minimum IR relaxation remains unresolved'
        elif model.Status == GRB.INFEASIBLE:
            conclusion = 'relaxed diagnostic proven infeasible; the difficulty is not solely hard IR'
            print('No feasible diagnostic incumbent was found.')
        else:
            conclusion = 'no feasible diagnostic incumbent; minimum IR relaxation remains unresolved'
            print('No feasible diagnostic incumbent was found.')
        report['feasibility_conclusion'] = conclusion
        if model.SolCount > 0 and report['validation_passed'] and directory is not None:
            model.write(str(directory / 'ir_slack_best.sol'))
        print(f'Conclusion: {conclusion}')
        save_report(report)
        if model.SolCount > 0 and not report['validation_passed']:
            raise ValueError('IR-slack candidate failed independent slack/BB/cost validation')
        return report
    finally:
        model.dispose()


def refine_crossings(points, evaluate, tolerance=.005):
    """Bracket zeroes of savings vs R, refining only observed sign changes.

    points maps parameter values to signed savings in DKK. evaluate(value)
    solves/evaluates another point. Returned brackets are sampled thresholds,
    not interpolated exact break-even values or claims outside the study range.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Refinement tolerance must be finite and positive")
    ordered = sorted(points)
    brackets = []
    for low, high in zip(ordered, ordered[1:]):
        gl, gh = float(points[low]), float(points[high])
        if gl * gh >= 0:
            continue
        for _ in range(40):
            if high - low <= tolerance:
                break
            mid = float((low + high) / 2)
            gm = float(evaluate(mid))
            if not np.isfinite(gm):
                raise ValueError("Nonfinite savings during threshold refinement")
            if gm == 0:
                low = high = mid
                gl = gh = 0.0
                break
            if gl * gm < 0:
                high, gh = mid, gm
            else:
                low, gl = mid, gm
        brackets.append(dict(lower=low, upper=high,
                             savings_at_lower_DKK=gl, savings_at_upper_DKK=gh))
    return brackets


def run_contract_sensitivity(
    community, output_dir, *, dimensions=("discount", "cap"), discounts=None,
    cap_factors=None, refine=True, solver=solve_community, reference_diagnostics=False,
):
    """Solve R once, then I and C per contract; export metrics and settlement.

    Discount and cap studies each start from an untouched copy of the base case.
    Values near observed aggregate break-even points are refined to brackets of
    width <= .005 in beta or f. Per-member IR counts describe returned LP duals.
    solver is injectable for independent verification of the same model matrix.
    """

    dimensions = tuple(dimensions)
    if not dimensions or any(d not in ("discount", "cap") for d in dimensions):
        raise ValueError("Study dimensions must be discount and/or cap")
    values_by_dimension = {
        "discount": list(CONTRACT_STUDIES["discount"]["values"] if discounts is None else discounts),
        "cap": list(CONTRACT_STUDIES["cap"]["values"] if cap_factors is None else cap_factors),
    }
    # Validate every requested value before starting any optimization.
    for dimension in dimensions:
        if len(values_by_dimension[dimension]) < 2:
            raise ValueError("Each study needs at least two parameter values")
        for value in values_by_dimension[dimension]:
            with_contract(community, **{CONTRACT_STUDIES[dimension]["parameter"]: value})
    started = time.perf_counter()
    reference = solver(community, model_type="R")
    reference_metrics = analyse_reference(community, reference)
    diagnostic = None
    if reference_diagnostics:
        diagnostic = reference_exceedance_range(community)
    reference_checks = validate_reference(community, reference_metrics, exceedance_range=diagnostic)
    if any(not passed for key, passed in reference_checks.items() if key != "exceedance_kWh"):
        raise ValueError("Primary R benchmark checks failed; investigate before the sensitivity study")

    output_dir = Path(output_dir)
    reports = {}
    for dimension in dimensions:
        folder = output_dir / dimension
        folder.mkdir(parents=True, exist_ok=True)
        study = CONTRACT_STUDIES[dimension]
        base_value = getattr(community.contract, study["base_attribute"])
        coarse_values = sorted(set(float(x) for x in values_by_dimension[dimension]) | {float(base_value)})
        cache = {}

        def evaluate(value):
            value = float(value)
            if value not in cache:
                case = with_contract(community, **{
                    study["parameter"]: value})
                point_start = time.perf_counter()
                individual = solver(case, model_type="I")
                centralized = solver(case, model_type="C")
                settlement = analyse_settlement(case, reference, individual, centralized)
                rows = analyse_contract_sensitivity(case, reference, individual, centralized, settlement, dimension, value)
                if rows[2]["total_objective_DKK"] > rows[1]["total_objective_DKK"] + 1e-5:
                    raise ValueError("C costs more than I under the same contract")
                cache[value] = (rows, settlement, time.perf_counter() - point_start)
                print(f"{dimension}={value:.5f}: I={rows[1]['total_objective_DKK']:.2f}, "
                      f"C={rows[2]['total_objective_DKK']:.2f} DKK; "
                      f"C members not worse off vs R={rows[2]['members_not_worse_off_vs_R']}/{len(case.members)}")
            return cache[value]

        for value in coarse_values:
            evaluate(value)
        thresholds = {}
        for kind, index in (("I", 1), ("C", 2)):
            gains = {value: cache[value][0][index]["savings_vs_R_DKK"] for value in coarse_values}
            brackets = (refine_crossings(gains, lambda value, j=index:
                        evaluate(value)[0][j]["savings_vs_R_DKK"]) if refine else [])
            thresholds[kind] = dict(
                break_even_brackets=brackets,
                sampled_zero_savings=[v for v, g in gains.items() if abs(g) <= 1e-5],
                minimum_coarse_savings_DKK=min(gains.values()),
                maximum_coarse_savings_DKK=max(gains.values()))
        rows = [row for value in sorted(cache) for row in cache[value][0]]
        for index, kind in ((1, "I"), (2, "C")):
            costs = [cache[value][0][index]["total_objective_DKK"] for value in sorted(cache)]
            if np.any(np.diff(costs) > 1e-5):
                raise ValueError(f"{kind} cost increased as {dimension} increased")
        members = [dict(dimension=dimension, parameter_value=value, **member)
                   for value in sorted(cache) for member in cache[value][1].members]
        report = dict(
            community=community.community, day=community.day, dimension=dimension,
            base_value=base_value, coarse_values=coarse_values, evaluated_values=sorted(cache),
            thresholds_against_R=thresholds, reference_checks=reference_checks,
            reference_exceedance_diagnostic=diagnostic,
            fixed_penalty_DKK_per_kWh=community.contract.penalty_DKK_per_kWh,
            fixed_discount=community.contract.tariff_discount_ratio if dimension == "cap" else None,
            fixed_cap_factor=community.contract.capacity_limit_daily_energy_factor if dimension == "discount" else None,
            hypothesis="I/C optimal costs cannot increase with more discount or more cap; R is fixed. C <= I. Individual gains need not be monotone.",
            units="One-hour intervals; costs DKK/day; powers kW; exceedances kWh/day",
            metering_note="R/I aggregate own-meter gross imports; C uses the shared meter. Individual contractual exceedance is separate from aggregate exceedance. Net feeder diagnostics use positive aggregate net exchange.",
            interpretation_note="No surplus redistribution. Counts refer to returned optimal dispatch/duals and do not prove uniqueness or feasibility under all optimal prices. A break-even bracket concerns aggregate dispatch cost, not every member's participation.",
            elapsed_seconds_by_value={str(value): cache[value][2] for value in sorted(cache)},
            validation_passed=True)
        export_contract_sensitivity(rows, members, report, folder)
        plot_contract_sensitivity(rows, folder, dimension, base_value, len(community.members), thresholds)
        reports[dimension] = report
    print(f"Sensitivity results saved to {output_dir} ({time.perf_counter() - started:.1f} s)")
    return reports


def solve_dp_study_point(community, *, time_limit=300, **options):
    """Return a DP incumbent and explicit search metadata, including no-incumbent runs."""
    optimization = CommunityModel(community, model_type='DP', **options).build()
    m = optimization.model
    try:
        m.Params.TimeLimit = time_limit
        m.optimize()
        names = {GRB.OPTIMAL:'OPTIMAL', GRB.INFEASIBLE:'INFEASIBLE', GRB.TIME_LIMIT:'TIME_LIMIT',
                 GRB.INF_OR_UNBD:'INF_OR_UNBD', GRB.INTERRUPTED:'INTERRUPTED'}
        bound = float(m.ObjBound)
        meta = dict(status_name=names.get(m.Status, f'STATUS_{m.Status}'), solver='Gurobi',
                    runtime_seconds=float(m.Runtime), solution_count=int(m.SolCount),
                    lower_bound_DKK=bound if np.isfinite(bound) else None)
        return (optimization._extract_results() if m.SolCount else None), meta
    finally:
        m.dispose()


def central_price_witness(community, centralized):
    """Construct an optimistic DP witness at C's supporting prices; verify separately."""
    prices = centralized.balance_duals.copy()
    members = {}
    for member in community.members:
        own = centralized.member_results[member.consumer_id]
        local = member.pv_marginal_cost*own.pv_kW.sum() + member.linear_disutility*own.deviation_kW.sum()
        members[member.consumer_id] = replace(own, objective_DKK=float(prices@own.net_exchange_kW+local))
    return replace(centralized, model_type='DP', member_results=members,
                   internal_prices=prices, balance_duals=None, solver_status=None,
                   mip_gap=None, best_bound_DKK=centralized.objective_DKK)


def run_dp_contract_sensitivity(community, output_dir, *, cap_factors=None, time_limit=300,
                                solver=solve_community, dp_solver=solve_dp_study_point,
                                response_ranges=True):
    """Q2 cap study: common benchmarks, supporting-price certificates and bounded searches.

    Recompute I/C per contract, keep R fixed, and verify actual follower responses.
    Impossible hard-IR points are certified by C>I; valid C-price witnesses avoid
    unnecessary MILPs. Search failure stays unresolved. No price discrimination,
    transfers, extra physical flexibility or changed billing is introduced.
    """
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('Time limit must be positive and finite')
    factors = sorted(set([1.,1.3,2.5,6.] if cap_factors is None else cap_factors)
                     | {float(community.contract.capacity_limit_daily_energy_factor)})
    if len(factors) < 2:
        raise ValueError('At least two distinct cap factors are required')
    cases = [with_contract(community, cap_factor=f) for f in factors]
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    reference = solver(community, model_type='R')
    reference_total = sum(v.objective_DKK for v in reference.values())
    rows, ranges, records = [], [], []
    for factor, case in zip(factors, cases):
        individual = solver(case, model_type='I')
        reference_costs = {cid: member.objective_DKK for cid, member in individual.items()}
        individual_total = sum(reference_costs.values())
        central = solver(case, model_type='C')
        witness = central_price_witness(case, central)
        witness_checks = validate_dp_responses(case, witness)
        # analyse_dp also checks bounds, meter accounting and reconstructed costs.
        witness_analysis = analyse_dp(case, reference, individual, central, witness)
        witness_analysis.summary.update(optimality_certified=True,
            optimality_certificate='C lower bound plus independently verified supporting-price witness',
            solver_status_name='NOT_RUN_CERTIFICATE')
        point = folder / f'f_{factor:g}'
        point.mkdir(exist_ok=True)
        export_dp_analysis(witness_analysis, point)
        base = dp_study_row(witness_analysis, factor, 'cap_only', outcome='OPTIMAL_CERTIFICATE',
                            method='C lower bound plus verified supporting-price witness',
                            lower_bound=central.objective_DKK, optimality_certified=True)
        rows.append(base)
        records.append(dict(cap_factor=factor, variant='cap_only', follower_checks=witness_checks))
        if response_ranges and np.isclose(factor, community.contract.capacity_limit_daily_energy_factor):
            ranges = [r for m in case.members for r in follower_exchange_ranges(m, witness.internal_prices)]
            plot_dp_response_ranges(ranges, witness_analysis.hourly, folder)
        selected = {'C-supported DP':dict(members=witness_analysis.members)}
        bb = witness if witness_analysis.summary['manager_budget_balanced'] else None
        for variant in ('BB','BB_IR'):
            if variant == 'BB_IR' and central.objective_DKK > individual_total+1e-5:
                row = dict.fromkeys(base)
                row.update(cap_factor=factor, cap_kW=float(case.contract.capacity_limit_kW[0]),
                           variant=variant, outcome='PROVEN_INFEASIBLE', method='aggregate affordability: C > I',
                           C_cost_DKK=central.objective_DKK, R_cost_DKK=reference_total,
                           I_cost_DKK=base['I_cost_DKK'], lower_bound_DKK=central.objective_DKK,
                           necessary_soft_IR_DKK=central.objective_DKK-individual_total,
                           optimality_certified=False)
                rows.append(row)
                continue
            candidate = bb
            has_ir = candidate is not None and all(
                candidate.member_results[cid].objective_DKK <= reference_costs[cid]+1e-5 for cid in case.member_ids)
            if candidate is not None and (variant == 'BB' or has_ir):
                candidate = replace(candidate, budget_balance=True, individual_rationality=variant=='BB_IR')
                meta = dict(status_name='FEASIBLE_CERTIFICATE', solver='supporting-price witness',
                            runtime_seconds=0., lower_bound_DKK=central.objective_DKK)
            else:
                options = dict(budget_balance=True)
                if variant == 'BB_IR':
                    options.update(individual_rationality=True, reference_costs_DKK=reference_costs)
                candidate, meta = dp_solver(case, time_limit=time_limit, **options)
            if candidate is None:
                row = dict.fromkeys(base)
                row.update(cap_factor=factor, cap_kW=float(case.contract.capacity_limit_kW[0]),
                           variant=variant, outcome=('PROVEN_INFEASIBLE' if meta['status_name']=='INFEASIBLE' else 'UNRESOLVED'),
                           method=meta['solver'], C_cost_DKK=central.objective_DKK, R_cost_DKK=reference_total,
                           I_cost_DKK=base['I_cost_DKK'], lower_bound_DKK=meta.get('lower_bound_DKK'),
                           runtime_seconds=meta.get('runtime_seconds'), optimality_certified=False)
            else:
                checks = validate_dp_responses(case, candidate)
                analysis = analyse_dp(case, reference, individual, central, candidate)
                if variant == 'BB':bb = candidate
                certified = abs(candidate.objective_DKK-central.objective_DKK) <= 1e-5 or candidate.solver_status==GRB.OPTIMAL
                analysis.summary.update(optimality_certified=certified, selected_method=meta['solver'])
                export_dp_analysis(analysis, point)
                selected[variant] = dict(members=analysis.members)
                row = dp_study_row(analysis, factor, variant,
                                   outcome='OPTIMAL_CERTIFICATE' if certified else 'FEASIBLE_INCUMBENT',
                                   method=meta['solver'], lower_bound=max(central.objective_DKK,meta.get('lower_bound_DKK') or central.objective_DKK),
                                   runtime=meta.get('runtime_seconds'), optimality_certified=certified)
                meta['follower_checks'] = checks
            rows.append(row)
            records.append(dict(cap_factor=factor, variant=variant, **meta))
            print(f"Q2 cap={factor:g}, {variant}: {row['outcome']}; cost={row['community_cost_DKK']}", flush=True)
        for row in rows:
            row['ir_benchmark'] = 'I'
        export_dp_study(rows, ranges, records, folder)
        if np.isclose(factor, community.contract.capacity_limit_daily_energy_factor):
            plot_dp_member_comparison(selected, folder)
    plot_dp_contract_study(rows, folder)
    return rows


def run_q2_report_plots(community, output_dir):
    """Regenerate report figures from saved matched outputs, without optimization.

    output_dir is the results day folder. Main figures and auditable data are
    saved under DP/report, with nonuniqueness/extra-case figures in appendix.
    """
    payload = load_dp_report_data(community, output_dir)
    folder = Path(output_dir)/'DP/report'
    cases = payload['cases']
    plot_dp_price_dispatch(cases,folder)
    plot_dp_member_comparison(cases,folder)
    plot_dp_contract_study(payload['study']['rows'],folder)
    plot_dp_response_ranges(payload['ranges'],cases['cap_only']['hourly'],folder/'appendix')
    base_factor = float(community.contract.capacity_limit_daily_energy_factor)
    successful = sorted(r['cap_factor'] for r in payload['study']['rows']
                        if r['variant']=='BB_IR' and r['optimality_certified']
                        and r['cap_factor']>base_factor)
    if successful:
        factor = successful[0]
        point = Path(output_dir)/'DP/cap_study'/f'f_{factor:g}'
        comparison = {'cap_only':json.loads((point/'cap_only.json').read_text()),
                      'BB_IR':json.loads((point/'budget_balance_ir.json').read_text())}
        plot_dp_price_dispatch(comparison,folder/'appendix',
                               stem=f'price_dispatch_f_{factor:g}'.replace('.','p'))
    print(f'Q2 report figures and selected data saved to: {folder}')
    return payload


def validate_fixed_price_response(community, output_dir):
    """Validate independent consumer LPs against deterministic DP member costs."""

    result_path = Path(output_dir) / "DP" / "cap_only.json"

    with result_path.open(encoding="utf-8") as f:
        dp_results = json.load(f)

    hourly = sorted(dp_results["hourly"], key=lambda row: row["hour"])

    prices = np.array(
        [row["dp_internal_price_DKK_per_kWh"] for row in hourly],
        dtype=float,
    )

    if len(prices) != 24:
        raise ValueError("Expected 24 hourly DP prices")

    dp_members = {
        row["consumer_id"]: row
        for row in dp_results["members"]
    }

    print("\n=== FIXED-PRICE CONSUMER RESPONSE VALIDATION ===")

    max_difference = 0.0

    for member in community.members:

        result = solve_fixed_price_member(member, prices)

        expected_cost = dp_members[member.consumer_id]["settled_cost_DP_DKK"]

        difference = abs(result.objective_DKK - expected_cost)

        max_difference = max(max_difference, difference)

        print(
            f"{member.consumer_id:<10} "
            f"Independent LP: {result.objective_DKK:>10.6f} DKK | "
            f"DP: {expected_cost:>10.6f} DKK | "
            f"Difference: {difference:.8f} DKK"
        )

    tolerance = 1e-5

    print(f"\nMaximum difference: {max_difference:.8f} DKK")

    if max_difference > tolerance:
        raise AssertionError(
            f"Fixed-price validation failed: {max_difference:.8f} DKK"
        )

    print("Validation: PASS")

def prepare_q3_scenarios(community, n=5, seed=1):
    """Prepare day-specific profile scenarios as scenario-specific InputData.

    With n=1, the scenario generator intentionally returns the unperturbed
    baseline (theta=1), rather than drawing a random preference scenario.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("Scenario count must be a positive integer")

    app, _ = sg.day_data(
        community.raw["appliance_params"],
        community.raw["bus_params"],
        community.raw["weekly_profiles"],
        community.day,
    )
    par = community.raw["params"]
    rules = sg.load_json("preference_uncertainty_params.json")
    scenarios = sg.draw_preference_scenarios(
        app,
        par,
        rules,
        n=n,
        seed=seed,
        quantities=("profile",),
    )

    prepared = []
    for scenario in scenarios:
        members = [
            with_preference_scenario(member, scenario)
            for member in community.members
        ]
        prepared.append({
            "id": scenario["id"],
            "probability": float(scenario["probability"]),
            "theta": scenario["theta"],
            "index": scenario["index"],
            "members": members,
        })
    if not np.isclose(
        sum(scenario["probability"] for scenario in prepared),
        1.0,
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("Generated preference scenario probabilities must sum to one")
    return prepared


def run_q3_fixed_price_evaluation(
    community,
    output_dir,
    *,
    n=5,
    seed=1,
    response_mode="independent",
    optimal_face_tolerance_DKK=1e-6,
    price_file=None,
):
    """Evaluate saved Q2 prices on nominal and uncertain preference draws."""
    from src.analysis import calculate_q3_reference_costs

    dp_path = Path(price_file) if price_file is not None else Path(output_dir) / "DP" / "cap_only.json"
    dp_record = dp_path.read_bytes()
    dp_results = json.loads(dp_record)
    if price_file is not None:
        summary = dp_results["summary"]
        if (summary["community"], summary["day"]) != (community.community, community.day):
            raise ValueError(f"{dp_path}: posted prices belong to a different community or day")
    price_export = {"filename": dp_path.name, "sha256": hashlib.sha256(dp_record).hexdigest()}

    hourly = sorted(dp_results["hourly"], key=lambda row: row["hour"])
    prices = np.asarray(
        [row["dp_internal_price_DKK_per_kWh"] for row in hourly],
        dtype=float,
    )
    baseline_scenarios = prepare_q3_scenarios(community, n=1, seed=seed)
    baseline_evaluation = evaluate_fixed_prices_under_uncertainty(
        community,
        prices,
        baseline_scenarios,
        response_mode=response_mode,
        optimal_face_tolerance_DKK=optimal_face_tolerance_DKK,
        evaluation_context="Deterministic_DP nominal",
    )
    scenarios = prepare_q3_scenarios(community, n=n, seed=seed)
    evaluation = (
        baseline_evaluation
        if n == 1
        else evaluate_fixed_prices_under_uncertainty(
            community,
            prices,
            scenarios,
            response_mode=response_mode,
            optimal_face_tolerance_DKK=optimal_face_tolerance_DKK,
            evaluation_context=f"Deterministic_DP uncertain_N{n}_seed{seed}",
        )
    )
    baseline_reference = calculate_q3_reference_costs(community, baseline_scenarios)
    scenario_reference = (
        baseline_reference
        if n == 1
        else calculate_q3_reference_costs(community, scenarios)
    )

    deterministic_dp_objective = float(
        dp_results["summary"]["objectives_DKK"]["DP"]
    )
    methods = []
    if response_mode in {"independent", "both", "all"}:
        methods.append("independent")
    if response_mode in {"optimistic", "both", "all"}:
        methods.append("optimistic")
    if response_mode in {"pessimistic", "all"}:
        methods.append("pessimistic")
    experiment_name = f"uncertain_N{n}_seed{seed}"

    def build_payload(evaluated, baseline, method, scenario_count, references, source_scenarios):
        baseline_cost = baseline["responses"][method][
            "expected_community_objective_DKK"
        ]
        summary = evaluated["responses"][method]
        source_members = {
            item["id"]: {member.consumer_id: member for member in item["members"]}
            for item in source_scenarios
        }
        selected_scenarios = []
        for scenario in evaluated["scenarios"]:
            response = scenario["responses"][method]
            member_metrics = {}
            member_schedules = {}
            for cid, result in response["member_results"].items():
                member = source_members[scenario["id"]][cid]
                metric = dict(response["members"][cid])
                reference_cost = references[scenario["id"]][cid]
                gain = reference_cost - metric["total_member_objective_DKK"]
                metric.update({
                    "reference_cost_DKK": reference_cost,
                    "gain_vs_I_DKK": gain,
                    "individual_rationality": gain >= -1e-5,
                })
                member_metrics[cid] = metric
                member_schedules[cid] = {
                    "load_kW": result.load_kW.tolist(),
                    "pv_kW": result.pv_kW.tolist(),
                    "net_exchange_kW": result.net_exchange_kW.tolist(),
                    "deviation_kW": result.deviation_kW.tolist(),
                    "soc_kWh": None if result.soc_kWh is None else result.soc_kWh.tolist(),
                    "charge_kW": None if result.charge_kW is None else result.charge_kW.tolist(),
                    "discharge_kW": (
                        None if result.discharge_kW is None
                        else result.discharge_kW.tolist()
                    ),
                    "objective_DKK": float(result.objective_DKK),
                }
            community_metrics = {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in response["community"].items()
            }
            selected_scenarios.append({
                "id": scenario["id"],
                "probability": scenario["probability"],
                "theta": scenario["theta"],
                "members": member_metrics,
                "member_schedules": member_schedules,
                "community": community_metrics,
                "manager_accounting": response["manager_accounting"],
                "solver_objective_DKK": response.get("solver_objective_DKK"),
                "solver_status": response.get("solver_status"),
                "runtime_seconds": response.get("runtime_seconds"),
                "best_objective_bound_DKK": response.get(
                    "best_objective_bound_DKK"
                ),
                "mip_gap": response.get("mip_gap"),
                "optimal_face_tolerance_DKK": response.get(
                    "optimal_face_tolerance_DKK"
                ),
                "optimality_proven": response.get("optimality_proven"),
                "independent_minus_optimistic_cost_DKK":
                    scenario.get("independent_minus_optimistic_cost_DKK"),
                "pessimistic_minus_independent_cost_DKK":
                    scenario.get("pessimistic_minus_independent_cost_DKK"),
                "pessimistic_minus_optimistic_cost_DKK":
                    scenario.get("pessimistic_minus_optimistic_cost_DKK"),
                "tie_breaking_cost_range_DKK":
                    scenario.get("tie_breaking_cost_range_DKK"),
            })
        expected_cost = summary["expected_community_objective_DKK"]
        return {
            "community": community.community,
            "day": community.day,
            "price_source": "deterministic DP Cap Only",
            "price_export": price_export,
            "response_method": method,
            "response_mode": response_mode,
            "optimal_face_tolerance_DKK": evaluated["optimal_face_tolerance_DKK"],
            "deterministic_dp_objective_DKK": deterministic_dp_objective,
            "nominal_community_objective_DKK": baseline_cost,
            "nominal_independent_community_objective_DKK":
                baseline["responses"]["independent"]["expected_community_objective_DKK"],
            "nominal_optimistic_community_objective_DKK":
                baseline["responses"].get("optimistic", {}).get(
                    "expected_community_objective_DKK"
                ),
            "nominal_pessimistic_community_objective_DKK":
                baseline["responses"].get("pessimistic", {}).get(
                    "expected_community_objective_DKK"
                ),
            "implementation_difference_DKK": baseline_cost - deterministic_dp_objective,
            "uncertainty_difference_DKK": expected_cost - baseline_cost,
            "expected_objective_change_vs_deterministic_dp_DKK":
                expected_cost - deterministic_dp_objective,
            "scenario_count": scenario_count,
            "seed": seed,
            "uncertain_quantity": "profile",
            "evaluation_scenario_count": len(evaluated["scenarios"]),
            "evaluation_scenario_seed": seed,
            "evaluation_scenario_ids": [
                int(item["id"]) for item in evaluated["scenarios"]
            ],
            "evaluation_scenario_probabilities": {
                str(item["id"]): float(item["probability"])
                for item in evaluated["scenarios"]
            },
            "evaluation_scenario_settings": {
                "uncertain_quantities": ["profile"],
                "mode": "aligned",
            },
            "scenario_costs_DKK": {
                str(item["id"]): float(
                    item["responses"][method]["community"]["total_objective_DKK"]
                )
                for item in evaluated["scenarios"]
            },
            "expected_objective_components_DKK":
                summary["expected_objective_components_DKK"],
            "expected_community_objective_DKK": expected_cost,
            "expected_capacity_exceedance_kWh":
                summary["expected_capacity_exceedance_kWh"],
            "probability_of_capacity_exceedance":
                summary["probability_of_capacity_exceedance"],
            "expected_independent_minus_optimistic_cost_DKK":
                evaluated["expected_independent_minus_optimistic_cost_DKK"],
            "expected_pessimistic_minus_independent_cost_DKK":
                evaluated["expected_pessimistic_minus_independent_cost_DKK"],
            "expected_pessimistic_minus_optimistic_cost_DKK":
                evaluated["expected_pessimistic_minus_optimistic_cost_DKK"],
            "expected_tie_breaking_cost_range_DKK":
                evaluated["expected_tie_breaking_cost_range_DKK"],
            "tolerance": evaluated["tolerance"],
            "objective_tolerance_DKK": evaluated["objective_tolerance_DKK"],
            "dt_hours": evaluated["dt_hours"],
            "interpretation_note": evaluated["interpretation_note"],
            "scenarios": selected_scenarios,
        }

    def write_tables(folder, evaluated, method, source_scenarios, references, scenario_count):
        source_members = {
            item["id"]: {member.consumer_id: member for member in item["members"]}
            for item in source_scenarios
        }
        scenario_rows, hourly_rows, member_rows, member_hourly = [], [], [], []
        expected_surplus = 0.0
        for scenario in evaluated["scenarios"]:
            response = scenario["responses"][method]
            sid = scenario["id"]
            probability = scenario["probability"]
            community_metrics = response["community"]
            base = {
                "response_mode": method,
                "scenario_id": sid,
                "probability": probability,
            }
            account = response["manager_accounting"]
            expected_surplus += probability * account["manager_surplus_DKK"]
            scenario_rows.append({
                **base,
                "total_community_objective_DKK":
                    community_metrics["total_objective_DKK"],
                **community_metrics["objective_components_DKK"],
                "daily_import_kWh": community_metrics["daily_import_kWh"],
                "daily_export_kWh": community_metrics["daily_export_kWh"],
                "peak_community_import_kW":
                    community_metrics["peak_community_import_kW"],
                "capacity_exceedance_kWh":
                    community_metrics["capacity_exceedance_kWh"],
                "maximum_capacity_exceedance_kW":
                    community_metrics["maximum_capacity_exceedance_kW"],
                "congested_hours": community_metrics["congested_hours"],
                "capacity_violated": not community_metrics["capacity_satisfied"],
                "solver_objective_DKK": response.get("solver_objective_DKK"),
                "solver_status": response.get("solver_status"),
                "runtime_seconds": response.get("runtime_seconds"),
                "best_objective_bound_DKK": response.get(
                    "best_objective_bound_DKK"
                ),
                "mip_gap": response.get("mip_gap"),
                "optimal_face_tolerance_DKK": response.get(
                    "optimal_face_tolerance_DKK"
                ),
                "optimality_proven": response.get("optimality_proven"),
                "independent_minus_optimistic_cost_DKK":
                    scenario.get("independent_minus_optimistic_cost_DKK"),
                "pessimistic_minus_independent_cost_DKK":
                    scenario.get("pessimistic_minus_independent_cost_DKK"),
                "pessimistic_minus_optimistic_cost_DKK":
                    scenario.get("pessimistic_minus_optimistic_cost_DKK"),
                "tie_breaking_cost_range_DKK":
                    scenario.get("tie_breaking_cost_range_DKK"),
                **account,
            })
            for t in range(community.members[0].n_hours):
                hourly_rows.append({
                    **base,
                    "hour": t + 1,
                    "internal_price_DKK_per_kWh": float(prices[t]),
                    "day_ahead_price_DKK_per_kWh": float(community.energy_price[t]),
                    "community_import_kW": community_metrics["community_import_kW"][t],
                    "community_export_kW": community_metrics["community_export_kW"][t],
                    "community_net_exchange_kW":
                        community_metrics["community_net_exchange_kW"][t],
                    "capacity_limit_kW": community_metrics["capacity_limit_kW"][t],
                    "capacity_exceedance_kW":
                        community_metrics["capacity_exceedance_kW"][t],
                    "capacity_violated": bool(
                        community_metrics["capacity_exceedance_kW"][t]
                        > evaluated["tolerance"]
                    ),
                })
            for cid, metrics in response["members"].items():
                member = source_members[sid][cid]
                schedule = response["member_results"][cid]
                reference_cost = references[sid][cid]
                gain = reference_cost - metrics["total_member_objective_DKK"]
                attributes = {
                    "consumer_id": cid,
                    "archetype": member.archetype,
                    "has_pv": member.has_pv,
                    "has_battery": member.has_battery,
                }
                member_rows.append({
                    **base,
                    **attributes,
                    **metrics,
                    "reference_cost_DKK": reference_cost,
                    "gain_vs_I_DKK": gain,
                    "individual_rationality": gain >= -1e-5,
                })
                for t in range(member.n_hours):
                    member_hourly.append({
                        **base,
                        **attributes,
                        "hour": t + 1,
                        "reference_load_kW": member.reference_load[t],
                        "actual_load_kW": schedule.load_kW[t],
                        "pv_generation_kW": schedule.pv_kW[t],
                        "battery_charge_kW":
                            schedule.charge_kW[t] if member.has_battery else 0,
                        "battery_discharge_kW":
                            schedule.discharge_kW[t] if member.has_battery else 0,
                        "battery_soc_kWh":
                            schedule.soc_kWh[t] if member.has_battery else "",
                        "net_exchange_kW": schedule.net_exchange_kW[t],
                        "absolute_load_deviation_kW": schedule.deviation_kW[t],
                    })
        tables = [
            scenario_rows,
            hourly_rows,
            member_rows,
            member_hourly,
        ]
        if any(not rows for rows in tables):
            raise ValueError(f"{folder}: refusing to export an empty Q3 table")
        for filename, rows in zip(
            ("scenario_metrics.csv", "hourly_metrics.csv", "member_metrics.csv",
             "member_hourly_metrics.csv"),
            tables,
        ):
            _q3_write_table(folder / filename, rows)
        summary = evaluated["responses"][method]
        _q3_write_table(folder / "summary_metrics.csv", [{
            "response_mode": method,
            "scenario_count": scenario_count,
            "seed": seed,
            "expected_community_objective_DKK":
                summary["expected_community_objective_DKK"],
            "expected_capacity_exceedance_kWh":
                summary["expected_capacity_exceedance_kWh"],
            "probability_of_capacity_exceedance":
                summary["probability_of_capacity_exceedance"],
            "expected_manager_surplus_DKK": expected_surplus,
            "expected_independent_minus_optimistic_cost_DKK":
                evaluated["expected_independent_minus_optimistic_cost_DKK"],
            "expected_pessimistic_minus_independent_cost_DKK":
                evaluated["expected_pessimistic_minus_independent_cost_DKK"],
            "expected_pessimistic_minus_optimistic_cost_DKK":
                evaluated["expected_pessimistic_minus_optimistic_cost_DKK"],
            "expected_tie_breaking_cost_range_DKK":
                evaluated["expected_tie_breaking_cost_range_DKK"],
            "total_solver_runtime_seconds":
                summary.get("total_solver_runtime_seconds"),
        }])
        (folder / "evaluation_metadata.json").write_text(json.dumps({
            "community": community.community,
            "day": community.day,
            "price_source": "deterministic DP Cap Only",
            "price_export": price_export,
            "response_method": method,
            "response_mode": response_mode,
            "scenario_count": scenario_count,
            "seed": seed,
            "scenario_ids": [item["id"] for item in evaluated["scenarios"]],
            "scenario_probabilities": {
                str(item["id"]): item["probability"]
                for item in evaluated["scenarios"]
            },
            "optimal_face_tolerance_DKK":
                evaluated["optimal_face_tolerance_DKK"],
            "constraint_tolerance": evaluated["tolerance"],
            "objective_reconstruction_tolerance_DKK":
                evaluated["objective_tolerance_DKK"],
            "expected_independent_minus_optimistic_cost_DKK":
                evaluated["expected_independent_minus_optimistic_cost_DKK"],
            "expected_pessimistic_minus_independent_cost_DKK":
                evaluated["expected_pessimistic_minus_independent_cost_DKK"],
            "expected_pessimistic_minus_optimistic_cost_DKK":
                evaluated["expected_pessimistic_minus_optimistic_cost_DKK"],
            "expected_tie_breaking_cost_range_DKK":
                evaluated["expected_tie_breaking_cost_range_DKK"],
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    root = Path(output_dir) / "Q3" / "fixed_price"
    output_sets = [
        ("nominal", baseline_evaluation, baseline_evaluation, 1,
         baseline_reference, baseline_scenarios),
        (experiment_name, evaluation, baseline_evaluation, n,
         scenario_reference, scenarios),
    ]
    for experiment, evaluated, baseline, scenario_count, references, source_scenarios in output_sets:
        for method in methods:
            payload = build_payload(
                evaluated, baseline, method, scenario_count, references, source_scenarios
            )
            result_path = root / experiment / method / "results.json"
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            write_tables(
                result_path.parent,
                evaluated,
                method,
                source_scenarios,
                references,
                scenario_count,
            )
            print(
                f"Saved {experiment} {method} evaluation: "
                f"{payload['expected_community_objective_DKK']:.6f} DKK "
                f"to {result_path}"
            )

    print("\n=== QUESTION 3: FIXED-PRICE EVALUATION ===")
    print(
        "Deterministic DP objective: "
        f"{payload['deterministic_dp_objective_DKK']:.6f} DKK"
    )
    return evaluation

def main() -> None:
    """Parse the experiment options and run the selected reproducible command."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base",
                    help=f"base or your own community; available: {list_communities()}")
    ap.add_argument("--day", default="d1", help="d1 (base case) ... d7")
    ap.add_argument("--members", action="store_true", help="Print every member's input summary")
    ap.add_argument("--demo", action="store_true", help="Run the Question 3 scenario demonstration")
    ap.add_argument("--q3-scenarios", action="store_true", help="Generate and validate Question 3 preference scenarios")
    ap.add_argument("--q3-evaluate", action="store_true",
                    help="Evaluate fixed Q2 DP prices under Question 3 preference scenarios")
    ap.add_argument(
        "--q3-response-mode",
        choices=["independent", "optimistic", "pessimistic", "both", "all"],
        default="independent",
        help="Follower response method for fixed-price Q3 evaluations",
    )
    ap.add_argument(
        "--q3-optimal-face-tolerance",
        type=float,
        default=1e-6,
        help="Allowed individual response objective gap [DKK] for Q3 evaluations",
    )
    ap.add_argument("--q3-scenario-count", type=int, default=5,
                    help="Number of equiprobable Question 3 scenarios (default: 5)")
    ap.add_argument("--q3-optimize", action="store_true",help="Optimize stochastic dynamic prices")
    ap.add_argument("--q3-seed", type=int, default=1,
                    help="Random seed for Question 3 preference scenarios (default: 1)")
    ap.add_argument("--q3-price-file", type=Path,
                    help="Saved cap-only price export for --q3-evaluate")
    ap.add_argument("--validate-fixed-prices", action="store_true", help="Validate independent consumer responses against Q2 DP results",)
    ap.add_argument("--model", choices=["R", "I", "C", "DP", "both", "all", "none"], default="all",
                    help="R, I, C, DP (Q2 Cap Only), both (R+I), all (R+I+C), or none")
    ap.add_argument("--verbose-solver", action="store_true", help="Show Gurobi solver output")
    ap.add_argument("--budget-balance", action="store_true", help="Enforce budget balance (requires --model DP)")
    ap.add_argument("--price-bound-extension", type=float, default=0.0,
                    help="Symmetric extension of DP internal price bounds in DKK/kWh")
    ap.add_argument("--individual-rationality", action="store_true",
                    help="Enforce individual rationality for DP + Budget Balance")
    diagnostics = ap.add_mutually_exclusive_group()
    diagnostics.add_argument("--feasibility-check", action="store_true",
                             help="Run feasibility-only diagnosis for DP + BB + IR")
    diagnostics.add_argument("--ir-slack-check", action="store_true",
                             help="Minimize individual rationality violations under hard Budget Balance")
    ap.add_argument("--bb-warm-start", action="store_true",
                    help="Solve BB first and reuse its full solution for --ir-slack-check")
    ap.add_argument("--settlement", action="store_true",
                    help="Calculate member benefits and manager budget (requires --model all)")
    ap.add_argument("--sensitivity", choices=["discount", "cap", "both"],
                    help="Q1 studies (--model all), or Q2 cap study (--model DP --sensitivity cap)")
    ap.add_argument("--discount-values", nargs="+", type=float,
                    help="Coarse beta values; base beta is always included")
    ap.add_argument("--cap-factors", nargs="+", type=float,
                    help="Coarse absolute cap-energy factors f; base f is always included")
    ap.add_argument("--no-refine", action="store_true", help="Skip break-even refinement")
    ap.add_argument("--reference-diagnostics", action="store_true",
                    help="Certify R's exceedance range across alternative economic optima")
    ap.add_argument("--report-plots", action="store_true",
                    help="Regenerate Q2 report figures from saved cap-study and soft-IR outputs; no optimization")
    ap.add_argument("--dp-time-limit", type=float, default=300,
                    help="Per-MILP time limit in the Q2 cap study [seconds]")
    ap.add_argument("--q3-expected-bb", action="store_true", help="Enforce expected budget balance in stochastic pricing",)
    ap.add_argument("--q3-expected-ir", action="store_true", help="Enforce expected individual rationality",)
    ap.add_argument("--q3-soft-ir", choices=("expected", "scenario"),
                    help="Use exact expected BB and minimize Model I IR shortfalls before cost")
    ap.add_argument("--q3-start", type=Path,
                    help="Verified matching BB-only or soft-IR .sol or .mst with its JSON sidecar")
    ap.add_argument( "--q3-risk-weight", type=float, default=0.0, help="CVaR risk weight (0 = risk-neutral)" )
    ap.add_argument("--q3-cvar-alpha", type=float, default=0.95, help="CVaR confidence level")
    ap.add_argument(
        "--q3-chance-epsilon",
        type=float,
        default=None,
        help="Maximum allowed probability of a joint daily feeder-cap violation."
    )
    ap.add_argument(
        "--q3-time-limit",
        type=float,
        default=300,
        help="Gurobi time limit in seconds for Q3 stochastic optimization."
    )
    q3_saved = ap.add_mutually_exclusive_group()
    q3_saved.add_argument('--q3-postprocess', action='store_true', help='Evaluate saved Q3 prices on common OOS scenarios')
    q3_saved.add_argument('--q3-plots', action='store_true', help='Plot saved Q3 results without solving')
    ap.add_argument(
        '--q3-plot-scope',
        choices=('postprocessing', 'fixed-price-responses', 'report', 'all'),
        default='postprocessing',
        help='Saved Q3 plots to generate (default: postprocessing)',
    )
    ap.add_argument('--q3-runs', nargs='+', help='Stems of stochastic result files to include')
    args = ap.parse_args()
    if args.q3_soft_ir and (not args.q3_optimize or args.q3_expected_ir):
        ap.error("--q3-soft-ir requires --q3-optimize and replaces --q3-expected-ir")
    if args.q3_start and not args.q3_soft_ir:
        ap.error("--q3-start is for --q3-optimize with --q3-soft-ir")
    if args.report_plots and (args.sensitivity or args.ir_slack_check or args.feasibility_check
                             or args.q3_scenarios or args.q3_evaluate or args.validate_fixed_prices
                             or args.settlement or args.reference_diagnostics or args.budget_balance
                             or args.individual_rationality or args.bb_warm_start
                             or args.price_bound_extension != 0 or args.dp_time_limit != 300):
        ap.error('--report-plots reads saved results; do not combine it with solve/diagnostic options')
    if args.q3_scenario_count < 1:
        ap.error("--q3-scenario-count must be a positive integer")
    if args.q3_plot_scope != 'postprocessing' and not args.q3_plots:
        ap.error('--q3-plot-scope requires --q3-plots')
    if args.q3_plot_scope in ('fixed-price-responses', 'report') and args.q3_runs:
        ap.error(f'--q3-runs cannot be combined with --q3-plot-scope {args.q3_plot_scope}')
    if args.q3_scenarios and args.q3_evaluate:
        ap.error("--q3-scenarios and --q3-evaluate are mutually exclusive")
    if args.q3_price_file is not None and not args.q3_evaluate:
        ap.error("--q3-price-file requires --q3-evaluate")
    if args.q3_response_mode != "independent" and not (
        args.q3_evaluate or args.q3_postprocess
    ):
        ap.error("--q3-response-mode requires --q3-evaluate or --q3-postprocess")
    if (
        not np.isfinite(args.q3_optimal_face_tolerance)
        or args.q3_optimal_face_tolerance < 0
    ):
        ap.error("--q3-optimal-face-tolerance must be finite and nonnegative")
    if args.q3_optimal_face_tolerance != 1e-6 and not (
        args.q3_evaluate or args.q3_postprocess
    ):
        ap.error(
            "--q3-optimal-face-tolerance requires --q3-evaluate or --q3-postprocess"
        )
    if args.q3_chance_epsilon is not None:
        if (
            not np.isfinite(args.q3_chance_epsilon)
            or not 0 <= args.q3_chance_epsilon <= 1
        ):
            ap.error("--q3-chance-epsilon must be between 0 and 1")
        if not args.q3_optimize:
            ap.error("--q3-chance-epsilon requires --q3-optimize")
    if not np.isfinite(args.q3_time_limit) or args.q3_time_limit <= 0:
        ap.error("--q3-time-limit must be positive and finite")
    if args.q3_time_limit != 300 and not args.q3_optimize:
        ap.error("--q3-time-limit is for --q3-optimize")
    if not np.isfinite(args.price_bound_extension) or args.price_bound_extension < 0:
        ap.error('--price-bound-extension must be finite and non-negative')
    if args.price_bound_extension != 0 and args.model != 'DP':
        ap.error('Nonzero --price-bound-extension requires --model DP')
    if args.feasibility_check and (args.model != 'DP' or not args.budget_balance or not args.individual_rationality):
        ap.error('--feasibility-check requires --model DP --budget-balance --individual-rationality')
    if args.ir_slack_check and (args.model != 'DP' or not args.budget_balance or not args.individual_rationality):
        ap.error('--ir-slack-check requires --model DP --budget-balance --individual-rationality')
    if args.bb_warm_start and not args.ir_slack_check:
        ap.error('--bb-warm-start requires --ir-slack-check')
    if args.budget_balance and args.model != 'DP':
        ap.error('--budget-balance requires --model DP')
    if args.individual_rationality and (args.model != 'DP' or not args.budget_balance):
        ap.error('--individual-rationality requires --model DP --budget-balance')
    if args.model == "DP" and (args.settlement or args.reference_diagnostics):
        ap.error("--settlement and --reference-diagnostics are Q1-only; Q2 uses its own analysis")
    if args.model == "DP" and args.sensitivity and (args.sensitivity != "cap" or args.budget_balance or args.individual_rationality or args.feasibility_check or args.ir_slack_check or args.price_bound_extension != 0 or args.discount_values or args.no_refine):
        ap.error("Q2 study requires --model DP --sensitivity cap with unchanged price bounds; it compares all variants")
    if not np.isfinite(args.dp_time_limit) or args.dp_time_limit <= 0:
        ap.error("--dp-time-limit must be positive and finite")
    if args.dp_time_limit != 300 and not (args.model == "DP" and (args.sensitivity or args.ir_slack_check)):
        ap.error("--dp-time-limit is for the Q2 cap study or IR-slack check")
    if (args.settlement or args.sensitivity) and args.model not in ("all", "DP"):
        ap.error("--settlement/--sensitivity requires --model all to calculate both member benchmarks")
    if (args.discount_values or args.cap_factors or args.no_refine) and not args.sensitivity:
        ap.error("Sweep values and --no-refine require --sensitivity")
    community = load_community(args.community, day=args.day)
    output_dir = RESULTS_DIR / args.community / args.day
    if args.q3_postprocess:
        run_q3_postprocessing(
            community,
            output_dir,
            runs=args.q3_runs,
            response_mode=args.q3_response_mode,
            optimal_face_tolerance_DKK=args.q3_optimal_face_tolerance,
        )
        return
    if args.q3_plots:
        run_q3_saved_plots(
            output_dir,
            runs=args.q3_runs,
            plot_scope=args.q3_plot_scope,
            scenario_count=args.q3_scenario_count,
            seed=args.q3_seed,
        )
        return
    print(community.summary(), "\n")
    if args.report_plots:
        run_q2_report_plots(community,output_dir)
        return
    if args.q3_scenarios:
        scenarios = prepare_q3_scenarios(
            community,
            n=args.q3_scenario_count,
            seed=args.q3_seed,
        )

        print("\n=== QUESTION 3: PREFERENCE SCENARIOS ===")

        for scenario in scenarios:
            print(
                f"\nScenario {scenario['id']} "
                f"(probability={scenario['probability']:.3f})"
            )

            for member in scenario["members"][:2]:
                print(
                    f"{member.consumer_id}: "
                    f"Reference energy = {np.sum(member.reference_load):.3f} kWh | "
                    f"Minimum energy = {member.min_daily_energy_kWh:.3f} kWh"
                )

        return
    if args.q3_optimize:
        run_q3_stochastic(
            community,
            output_dir,
            n=args.q3_scenario_count,
            seed=args.q3_seed,
            expected_bb=args.q3_expected_bb or bool(args.q3_soft_ir),
            expected_ir=args.q3_expected_ir,
            risk_weight=args.q3_risk_weight,
            cvar_alpha=args.q3_cvar_alpha,
            chance_epsilon=args.q3_chance_epsilon,
            time_limit=args.q3_time_limit,
            soft_ir=args.q3_soft_ir,
            start_path=args.q3_start,
        )
        return
    if args.q3_evaluate:
        run_q3_fixed_price_evaluation(
            community,
            output_dir,
            n=args.q3_scenario_count,
            seed=args.q3_seed,
            response_mode=args.q3_response_mode,
            optimal_face_tolerance_DKK=args.q3_optimal_face_tolerance,
            price_file=args.q3_price_file,
        )
        return
    if args.validate_fixed_prices:
        validate_fixed_price_response(community, output_dir)
        return
    if args.sensitivity and args.model == "DP":
        run_dp_contract_sensitivity(community, output_dir / "DP" / "cap_study",
                                    cap_factors=args.cap_factors, time_limit=args.dp_time_limit)
        return
    if args.sensitivity:
        dimensions = ("discount", "cap") if args.sensitivity == "both" else (args.sensitivity,)
        run_contract_sensitivity(
            community, output_dir / "sensitivity", dimensions=dimensions,
            discounts=args.discount_values, cap_factors=args.cap_factors,
            refine=not args.no_refine,
            solver=partial(solve_community, verbose=args.verbose_solver),
            reference_diagnostics=args.reference_diagnostics)
        return
    if args.members:
        for member in community.members:
            print(member.summary(), "\n")
    if args.feasibility_check or args.ir_slack_check:
        reference = solve_individual_contracts(community, verbose=args.verbose_solver)
        if args.ir_slack_check:
            label = format(args.price_bound_extension, '.12g').replace('.', 'p')
            diagnose_bb_ir_slacks(
                community, reference, price_bound_extension=args.price_bound_extension,
                bb_warm_start=args.bb_warm_start, time_limit=args.dp_time_limit,
                output_dir=output_dir / 'DP' / 'diagnostics' / f'bb_ir_I_delta_{label}',
            )
        else:
            diagnose_bb_ir_feasibility(community, reference, price_bound_extension=args.price_bound_extension)
        return
    if args.model == "DP":
        run_dp_cap_only(community, output_dir / "DP", verbose=args.verbose_solver,
                        budget_balance=args.budget_balance, individual_rationality=args.individual_rationality,
                        price_bound_extension=args.price_bound_extension)
    else:
        run_base_case(community, output_dir, model=args.model, settlement=args.settlement,
                      reference_diagnostics=args.reference_diagnostics, verbose=args.verbose_solver)
    if args.demo:
        import runpy
        runpy.run_module("src.scenario_generation", run_name="__main__")

def diagnose_q3_responses(optimization, evaluation, prices, community):
        """Compare optimistic KKT and independent LP responses."""

        member_rows = []
        hourly_rows = []
        T = range(len(prices))
        cap = np.asarray(community.contract.capacity_limit_kW)

        for scenario in evaluation["scenarios"]:
            s = scenario["id"]

            for cid, independent in scenario["member_results"].items():
                block = optimization.blocks[s, cid]

                # Consumer schedule selected by the optimistic model
                optimistic_net = np.array([
                    block.net_exchange[t].getValue() for t in T
                ])

                # Consumer objective under the optimistic schedule
                optimistic_cost = float(
                    np.dot(prices, optimistic_net)
                    + block.physical_cost.getValue()
                    + block.disutility_cost.getValue()
                )

                # Consumer objective from KKT duality
                dual_cost = float(
                    optimization.follower_cost[s, cid].getValue()
                )

                # Independently optimized consumer objective
                independent_cost = float(independent.objective_DKK)

                member_rows.append({
                    "scenario": s,
                    "consumer_id": cid,
                    "optimistic_cost_DKK": optimistic_cost,
                    "independent_cost_DKK": independent_cost,
                    "objective_difference_DKK": (
                        independent_cost - optimistic_cost
                    ),
                    "duality_error_DKK": dual_cost - optimistic_cost,
                    "maximum_exchange_difference_kW": float(
                        np.max(np.abs(
                            optimistic_net - independent.net_exchange_kW
                        ))
                    ),
                })

            # Compare feeder imports hour by hour
            optimistic_import = np.array([
                optimization.imports[s][t].X for t in T
            ])

            independent_import = scenario["community"]["community_import_kW"]

            for t in T:
                hourly_rows.append({
                    "scenario": s,
                    "hour": t + 1,
                    "price_DKK_per_kWh": float(prices[t]),
                    "optimistic_import_kW": float(optimistic_import[t]),
                    "independent_import_kW": float(independent_import[t]),
                    "cap_kW": float(cap[t]),
                })

        return member_rows, hourly_rows


def _canonical_q3_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return {
            field.name: _canonical_q3_value(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, dict):
        return {
            str(key): _canonical_q3_value(value[key])
            for key in sorted(value, key=str)
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_q3_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"Unsupported Q3 scenario fingerprint value: {type(value).__name__}"
    )


def _q3_warm_start_identity(community, scenarios, n, seed):
    settings = {
        "uncertain_quantities": ["profile"],
        "mode": "aligned",
    }
    fingerprint_data = {
        "settings": settings,
        "community_data": community,
        "scenarios": scenarios,
    }
    canonical = json.dumps(
        _canonical_q3_value(fingerprint_data),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return {
        "community": community.community,
        "day": community.day,
        "scenario_count": int(n),
        "seed": int(seed),
        "scenario_generation_settings": settings,
        "scenario_data_sha256": hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest(),
    }


def _q3_stochastic_variant(prefix, expected_bb, expected_ir, risk_weight, cvar_alpha):
    if expected_bb and expected_ir:
        variant = f"{prefix}_expected_BB_IR"
    elif expected_bb:
        variant = f"{prefix}_expected_BB"
    elif expected_ir:
        variant = f"{prefix}_expected_IR"
    else:
        variant = f"{prefix}_cap_only"

    if risk_weight > 0:
        cvar_label = (
            f"CVaR_a{cvar_alpha:g}_lambda{risk_weight:g}"
            .replace(".", "p")
        )
        variant = f"{variant}_{cvar_label}"

    return variant


def _q3_stochastic_result_path(
    output_dir, variant, n, seed, chance_epsilon
):
    result_suffix = f"_N{n}"
    if chance_epsilon is not None:
        epsilon_label = f"{chance_epsilon:g}".replace(".", "p")
        result_suffix += f"_eps{epsilon_label}"
    result_suffix += f"_seed{seed}"
    return (
        Path(output_dir) / "Q3" / "stochastic"
        / f"{variant}{result_suffix}.json"
    )


def _q3_file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _submit_q3_mip_start(
    optimization,
    source_json_path,
    source_solution_path,
    scenario_identity,
    expected_bb,
    expected_ir,
    log_path,
):
    start_info = {
        "submitted": False,
        "accepted": None,
        "source_solution": str(source_solution_path),
        "log_file": None,
        "reason": None,
    }

    if not source_solution_path.is_file() or not source_json_path.is_file():
        start_info["reason"] = "No matching risk-neutral solution and metadata files."
        print("No matching risk-neutral .sol file; solving without a MIP start.")
        return start_info

    source_payload = json.loads(
        source_json_path.read_text(encoding="utf-8")
    )
    if (
        source_payload.get("warm_start_identity") != scenario_identity
        or source_payload.get("risk_weight") != 0.0
        or source_payload.get("chance_epsilon") is not None
        or source_payload.get("expected_budget_balance") != expected_bb
        or source_payload.get("expected_individual_rationality") != expected_ir
        or source_payload.get("solution_file_sha256")
        != _q3_file_sha256(source_solution_path)
    ):
        start_info["reason"] = (
            "Risk-neutral solution metadata or solution-file hash does not match."
        )
        print("Ignoring risk-neutral .sol: metadata or solution hash does not match.")
        return start_info

    model = optimization.model
    model.Params.LogFile = str(log_path)
    model.update()
    model.read(str(source_solution_path))

    capacity = optimization.community.contract.capacity_limit_kW
    feasibility_tolerance = 1e-6
    for scenario in optimization.scenarios:
        s = scenario["id"]
        imports = []
        for t in optimization.T:
            start_value = float(optimization.imports[s][t].Start)
            if not np.isfinite(start_value) or abs(start_value) >= GRB.INFINITY:
                raise ValueError(
                    f"Risk-neutral .sol has no import start for scenario {s}, hour {t}"
                )
            imports.append(start_value)

        optimization.chance_violation[s].Start = int(
            any(
                imports[t] > float(capacity[t]) + feasibility_tolerance
                for t in optimization.T
            )
        )

    model.update()
    start_info.update(
        submitted=True,
        log_file=str(log_path),
    )
    print(
        "Matching risk-neutral solution loaded by variable name; "
        "chance-indicator starts set from its imports."
    )
    return start_info


def _q3_mip_start_acceptance(log_path):
    log_path = Path(log_path)
    if not log_path.is_file():
        return None

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if (
        "Loaded user MIP start with objective" in log_text
        or "User MIP start produced solution with objective" in log_text
    ):
        return True
    if "User MIP start did not produce a new incumbent solution" in log_text:
        return False
    return None


def load_q3_financial_start(optimization, path, identity):
    """Project a verified start onto the reduced KKT and initialize Model I slacks."""
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (path.suffix not in (".sol", ".mst")
            or meta.get("warm_start_identity") != identity
            or not meta.get("expected_budget_balance")
            or (meta.get("solution_file_sha256") or meta.get("start_sha256")) != _q3_file_sha256(path)):
        raise ValueError(f"{path}: warm start does not match data, expected BB, or file hash")
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split()
            values[key] = float(value)
    if not meta.get("reduced_kkt"):
        for old_dual, transfers in optimization.kkt_start_dual_transfers.items():
            amount = values.get(old_dual, 0)
            if amount <= 0 or values.get(old_dual.removesuffix("_dual") + "_active", 1) < 0.5:
                continue
            for name, fraction in transfers:
                dual = name + "_dual"
                values[dual] = values.get(dual, 0) + amount * fraction
                values[name + "_active"] = 1
    prices = np.array([values[f"price[{t}]"] for t in optimization.T])
    margins = {cid: [] for cid in optimization.community.member_ids}
    for scenario in optimization.scenarios:
        for member in scenario["members"]:
            cid, sid = member.consumer_id, scenario["id"]
            cost = solve_fixed_price_member(member, prices).objective_DKK
            margin = cost - optimization.reference_costs_DKK[sid][cid]
            weight = 1.0 if optimization.soft_ir == "scenario" else scenario["probability"]
            margins[cid].append(weight * margin)
    for cid, shortfalls in margins.items():
        shortfall = max(shortfalls) if optimization.soft_ir == "scenario" else sum(shortfalls)
        values[f"ir_slack[{cid}]"] = max(0.0, shortfall) + 1e-8
    optimization.model.update()
    if optimization.cvar_cost is not None:
        costs = []
        for scenario in optimization.scenarios:
            expression = optimization.scenario_cost[scenario["id"]]
            terms = [(expression.getVar(k).VarName, expression.getCoeff(k))
                     for k in range(expression.size())]
            if not all(name in values for name, _ in terms):
                break
            cost = expression.getConstant() + sum(values[name] * coef for name, coef in terms)
            costs.append((cost, scenario["probability"], scenario["id"]))
        if len(costs) == len(optimization.scenarios):
            costs.sort()
            threshold_index = np.searchsorted(np.cumsum([p for _, p, _ in costs]), optimization.cvar_alpha)
            threshold = costs[min(threshold_index, len(costs) - 1)][0]
            values["cvar_eta"] = threshold
            for cost, _, sid in costs:
                values[f"cvar_excess[{sid}]"] = max(0.0, cost - threshold)
    for var in optimization.model.getVars():
        if var.VarName in values:
            var.Start = values[var.VarName]
    return values


def run_q3_stochastic(community, output_dir, *, n=5, seed=1, expected_bb=False, expected_ir=False,
                      risk_weight=0.0, cvar_alpha=0.95, chance_epsilon=None, time_limit=300,
                      soft_ir=None, start_path=None):

    # 1. Generate training scenarios
    scenarios = prepare_q3_scenarios(
        community, n=n, seed=seed
    )
    warm_start_identity = _q3_warm_start_identity(
        community, scenarios, n, seed
    )

    variant_prefix = "CC" if chance_epsilon is not None else "RN"
    variant = _q3_stochastic_variant(
        variant_prefix, expected_bb, expected_ir, risk_weight, cvar_alpha
    )
    if soft_ir:
        variant += f"_soft_I_{soft_ir}"
    result_path = _q3_stochastic_result_path(
        output_dir, variant, n, seed, chance_epsilon
    )
    result_suffix = result_path.stem[len(variant):]
    result_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Optimize stochastic prices

    # Reference costs for Expected IR
    reference_costs_DKK = calculate_q3_reference_costs(community, scenarios) if expected_ir or soft_ir else None

    optimization = StochasticPricingModel(
        community, scenarios, verbose=True, expected_budget_balance=expected_bb, expected_individual_rationality=expected_ir, reference_costs_DKK=reference_costs_DKK,
        risk_weight=risk_weight, cvar_alpha=cvar_alpha,
        chance_epsilon=chance_epsilon, time_limit=time_limit, soft_ir=soft_ir,
        reduce_kkt=bool(soft_ir),
    ).build()

    warm_start_info = {
        "submitted": False,
        "accepted": None,
        "source_solution": None,
        "log_file": None,
        "reason": "Chance constraints are disabled.",
    }
    if start_path is not None:
        if start_path.resolve() == result_path.with_suffix(".sol").resolve():
            raise ValueError("Choose a start from a different result path to preserve its checkpoint")
        log_path = result_path.with_suffix(".log")
        log_path.unlink(missing_ok=True)
        optimization.model.Params.LogFile = str(log_path)
        load_q3_financial_start(optimization, start_path, warm_start_identity)
        warm_start_info.update(submitted=True, source_solution=str(start_path), log_file=str(log_path),
                               reason="Verified expected-budget-balance start")
    elif chance_epsilon is not None and not soft_ir:
        risk_neutral_variant = _q3_stochastic_variant(
            "RN", expected_bb, expected_ir, 0.0, cvar_alpha
        )
        risk_neutral_json_path = _q3_stochastic_result_path(
            output_dir, risk_neutral_variant, n, seed, None
        )
        warm_start_info = _submit_q3_mip_start(
            optimization,
            risk_neutral_json_path,
            risk_neutral_json_path.with_suffix(".sol"),
            warm_start_identity,
            expected_bb,
            expected_ir,
            result_path.with_suffix(".log"),
        )

    result = optimization.solve()

    solution_path = result_path.with_suffix(".sol")
    solution_file_sha256 = None
    if result["has_solution"]:
        optimization.model.write(str(solution_path))
        solution_file_sha256 = _q3_file_sha256(solution_path)
        print(f"Complete Gurobi solution saved to: {solution_path}")

    if warm_start_info["submitted"]:
        optimization.model.Params.LogFile = ""
        warm_start_info["accepted"] = _q3_mip_start_acceptance(
            warm_start_info["log_file"]
        )
        if warm_start_info["accepted"] is True:
            print("Gurobi accepted a feasible incumbent from the MIP start.")
        elif warm_start_info["accepted"] is False:
            print("Gurobi did not accept the MIP start as a feasible incumbent.")
        else:
            print(
                "MIP-start acceptance was not identified in the solver log; "
                f"inspect {warm_start_info['log_file']}."
            )

    status_names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
    }
    solver_status_name = status_names.get(
        result["solver_status"], str(result["solver_status"])
    )
    financial_metadata = dict(
        run_id=result_path.stem, soft_ir_mode=soft_ir, ir_benchmark="I" if reference_costs_DKK else None,
        reduced_kkt=bool(soft_ir), priority_results=result["priority_results"],
        best_bound_DKK=result["best_bound_DKK"],
    )

    if not result["has_solution"]:
        print("\n=== Q3 STOCHASTIC RESULTS ===")
        if result["solver_status"] == GRB.INFEASIBLE:
            termination_message = (
                "Stochastic model is infeasible; no solution values were extracted."
            )
        else:
            termination_message = (
                "No feasible incumbent; solution values are unavailable."
            )
        print(termination_message)
        print(f"Solver status: {solver_status_name}")
        print("MIP gap: unavailable (no feasible incumbent)")
        print(f"Runtime: {result['runtime_seconds']:.2f} s")

        if result["chance_epsilon"] is not None:
            print("\n=== Q3 CHANCE-CONSTRAINED RESULTS ===")
            print(f"Chance tolerance epsilon:            {result['chance_epsilon']:.2f}")
            print("Allowed violation probability:       unavailable")
            print("Actual in-sample violation prob.:    unavailable")
            print("Chance constraint satisfied:         unavailable")
            print(f"Solver status:                       {solver_status_name}")
            print(f"Runtime:                             {result['runtime_seconds']:.2f} s")

        failure_payload = {
            **financial_metadata,
            "in_sample_count": n,
            "in_sample_seed": seed,
            "out_of_sample_count": 100,
            "out_of_sample_seed": 999,
            "solution_available": False,
            "solution_file": None,
            "termination_message": termination_message,
            "prices_DKK_per_kWh": None,
            "in_sample_expected_cost_DKK": None,
            "independent_in_sample_cost_DKK": None,
            "independent_deterministic_cost_DKK": None,
            "in_sample_scenario_costs_DKK": None,
            "out_of_sample_expected_cost_DKK": None,
            "out_of_sample_cap_violation_probability": None,
            "solver_status": result["solver_status"],
            "solver_status_name": solver_status_name,
            "mip_gap": None,
            "runtime_seconds": result["runtime_seconds"],
            "time_limit_seconds": result["time_limit_seconds"],
            "expected_budget_balance": expected_bb,
            "expected_individual_rationality": expected_ir,
            "risk_weight": result["risk_weight"],
            "cvar_alpha": result["cvar_alpha"],
            "in_sample_cvar_DKK": None,
            "risk_adjusted_objective_DKK": None,
            "chance_epsilon": result["chance_epsilon"],
            "chance_violation_indicators": None,
            "chance_allowed_probability": None,
            "chance_actual_violation_probability": None,
            "chance_constraint_satisfied": None,
            "warm_start_identity": warm_start_identity,
            "solution_file_sha256": None,
            "warm_start": warm_start_info,
        }
        result_path.write_text(
            json.dumps(failure_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8"
        )
        print(f"\nStatus-only results saved to: {result_path}")
        return result


    # Validate Expected IR
    max_ir_violation = None

    if expected_ir:
        ir_margins = {}

        for cid in community.member_ids:
            expected_dp = sum(
                float(s["probability"])
                * optimization.follower_cost[
                    s["id"], cid
                ].getValue()
                for s in scenarios
            )

            expected_r = sum(
                float(s["probability"])
                * reference_costs_DKK[s["id"]][cid]
                for s in scenarios
            )

            ir_margins[cid] = expected_dp - expected_r

        max_ir_violation = max(
            0.0, max(ir_margins.values())
        )

        print("\n=== EXPECTED IR VALIDATION ===")
        print(
            f"Maximum expected IR violation: "
            f"{max_ir_violation:.8f} DKK"
        )
        print(
            "Expected IR validation:",
            "PASS" if max_ir_violation <= 1e-5 else "FAIL"
        )


    # 3. Independent in-sample evaluation
    in_sample_evaluation = evaluate_fixed_prices_under_uncertainty(
        community, result["prices"], scenarios
    )

    # 4. Validate individual consumer responses
    member_diagnostics, hourly_diagnostics = diagnose_q3_responses(
        optimization,
        in_sample_evaluation,
        result["prices"],
        community,
    )

    max_cost_error = max(
        abs(row["objective_difference_DKK"])
        for row in member_diagnostics
    )

    max_duality_error = max(
        abs(row["duality_error_DKK"])
        for row in member_diagnostics
    )
    if soft_ir:
        probabilities = {s["id"]: s["probability"] for s in scenarios}
        margins = {cid: [] for cid in community.member_ids}
        for row in member_diagnostics:
            sid, cid = row["scenario"], row["consumer_id"]
            difference = row["independent_cost_DKK"] - reference_costs_DKK[sid][cid]
            margins[cid].append(difference if soft_ir == "scenario" else probabilities[sid] * difference)
        shortfalls = {cid: max(0.0, max(values) if soft_ir == "scenario" else sum(values))
                      for cid, values in margins.items()}
        slacks = result["ir_slacks_DKK"]
        if any(value > slacks[cid] + 1e-4 for cid, value in shortfalls.items()):
            raise ValueError("Independent Model I shortfalls exceed fitted slacks")
        surplus = 0.0
        beta = community.contract.tariff_discount_ratio
        buy = community.energy_price + (1 - beta) * community.import_tariff
        sell = community.energy_price - (1 - beta) * community.export_tariff
        for scenario in scenarios:
            sid = scenario["id"]
            blocks = [optimization.blocks[sid, cid] for cid in community.member_ids]
            net = np.sum([[block.net_exchange[t].getValue() for t in optimization.T]
                          for block in blocks], axis=0)
            imp, exp = np.maximum(0, net), np.maximum(0, -net)
            excess = np.maximum(0, imp - community.contract.capacity_limit_kW)
            for actual, variables in ((imp, optimization.imports), (exp, optimization.exports),
                                      (excess, optimization.exceedance)):
                if not np.allclose(actual, [variables[sid][t].X for t in optimization.T], atol=1e-5, rtol=0):
                    raise ValueError(f"Scenario {sid}: reconstructed meter differs from the fit")
            bill = buy @ imp - sell @ exp + community.contract.penalty_DKK_per_kWh * excess.sum()
            local = sum(block.physical_cost.getValue() + block.disutility_cost.getValue() for block in blocks)
            if abs(bill + local - result["scenario_costs_DKK"][sid]) > 1e-4:
                raise ValueError(f"Scenario {sid}: reconstructed community cost differs from the fit")
            surplus += probabilities[sid] * (result["prices"] @ net - bill)
        if abs(surplus) > 1e-4 or abs(surplus - result["expected_manager_surplus_DKK"]) > 1e-4:
            raise ValueError("Expected budget balance fails validation")
        financial_metadata.update(ir_slacks_DKK=slacks, reconstructed_ir_shortfalls_DKK=shortfalls,
                                  reconstructed_expected_manager_surplus_DKK=surplus)

    max_exchange_difference = max(
        row["maximum_exchange_difference_kW"]
        for row in member_diagnostics
    )

    print("\n=== Q3 FOLLOWER VALIDATION ===")
    print(f"Maximum objective difference: {max_cost_error:.8f} DKK")
    print(f"Maximum duality error: {max_duality_error:.8f} DKK")
    print(f"Maximum exchange difference: {max_exchange_difference:.4f} kW")

    if max(max_cost_error, max_duality_error) > 1e-4:
        raise AssertionError(
            "KKT and independent LP objectives differ"
        )

    print("Follower optimality validation: PASS")

    # 5. Compare community costs for the same scenarios
    print("\n=== IN-SAMPLE COMMUNITY COMPARISON ===")

    for scenario in in_sample_evaluation["scenarios"]:
        s = scenario["id"]

        optimistic = result["scenario_costs_DKK"][s]
        independent = scenario["community"]["total_objective_DKK"]

        print(
            f"Scenario {s}: "
            f"Optimistic = {optimistic:.2f} DKK | "
            f"Independent = {independent:.2f} DKK | "
            f"Difference = {independent - optimistic:+.2f} DKK"
        )

    # 6. Independent deterministic baseline
    baseline = evaluate_fixed_prices_under_uncertainty(
        community,
        result["prices"],
        prepare_q3_scenarios(community, n=1, seed=seed),
    )

    # 7. Independent out-of-sample evaluation
    test_scenarios = prepare_q3_scenarios(
        community, n=100, seed=999
    )

    evaluation = evaluate_fixed_prices_under_uncertainty(
        community,
        result["prices"],
        test_scenarios,
    )

    # 8. Print summary
    print("\n=== Q3 STOCHASTIC RESULTS ===")

    print(
        "Optimistic in-sample cost:",
        result["expected_cost_DKK"]
    )

    print(
        "Independent in-sample cost:",
        in_sample_evaluation["expected_community_objective_DKK"]
    )

    print(
        "Independent deterministic cost:",
        baseline["expected_community_objective_DKK"]
    )

    print(
        "Out-of-sample expected cost:",
        evaluation["expected_community_objective_DKK"]
    )

    print(
        "Out-of-sample cap violation probability:",
        evaluation["probability_of_capacity_exceedance"]
    )

    print( "Expected manager surplus:", result["expected_manager_surplus_DKK"])
    print("Risk weight:", result["risk_weight"])
    print("CVaR alpha:", result["cvar_alpha"])
    print("In-sample CVaR [DKK]:", result["cvar_cost_DKK"])
    print(
        "Risk-adjusted objective [DKK]:",
        result["risk_adjusted_objective_DKK"]
    )
    print("Solver status:", result["solver_status"])
    print("MIP gap:", result["mip_gap"])
    print(f"Runtime: {result['runtime_seconds']:.2f} s")

    if result["chance_epsilon"] is not None:
        print("\n=== Q3 CHANCE-CONSTRAINED RESULTS ===")
        print(f"Chance tolerance epsilon:            {result['chance_epsilon']:.2f}")
        print(
            "Allowed violation probability:       "
            f"{result['chance_allowed_probability']:.4f}"
        )
        print(
            "Actual in-sample violation prob.:    "
            f"{result['chance_actual_violation_probability']:.4f}"
        )
        print(
            "Chance constraint satisfied:         "
            f"{result['chance_constraint_satisfied']}"
        )
        print(f"Solver status:                       {solver_status_name}")
        print(f"Runtime:                             {result['runtime_seconds']:.2f} s")

    # Save member diagnostics
    member_path = (
        result_path.parent
        / f"member_diagnostics_{variant}{result_suffix}.csv"
    )

    with member_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=member_diagnostics[0].keys()
        )
        writer.writeheader()
        writer.writerows(member_diagnostics)

    # 11. Save hourly diagnostics
    hourly_path = (
        result_path.parent
        / f"hourly_diagnostics_{variant}{result_suffix}.csv"
    )

    with hourly_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=hourly_diagnostics[0].keys()
        )
        writer.writeheader()
        writer.writerows(hourly_diagnostics)

    # 12. Save JSON results
    payload = {
        **financial_metadata,
        "in_sample_count": n,
        "in_sample_seed": seed,
        "out_of_sample_count": 100,
        "out_of_sample_seed": 999,
        "solution_available": True,
        "solution_file": str(solution_path),
        "solution_file_sha256": solution_file_sha256,
        "warm_start_identity": warm_start_identity,
        "warm_start": warm_start_info,

        "prices_DKK_per_kWh": result["prices"].tolist(),

        "in_sample_expected_cost_DKK":
            result["expected_cost_DKK"],

        "independent_in_sample_cost_DKK":
            in_sample_evaluation["expected_community_objective_DKK"],

        "independent_deterministic_cost_DKK":
            baseline["expected_community_objective_DKK"],

        "in_sample_scenario_costs_DKK":
            result["scenario_costs_DKK"],

        "out_of_sample_expected_cost_DKK":
            evaluation["expected_community_objective_DKK"],

        "out_of_sample_scenario_ids": [
            int(scenario["id"]) for scenario in evaluation["scenarios"]
        ],
        "out_of_sample_scenario_probabilities": {
            str(scenario["id"]): float(scenario["probability"])
            for scenario in evaluation["scenarios"]
        },
        "out_of_sample_scenario_costs_DKK": {
            str(scenario["id"]): float(
                scenario["community"]["total_objective_DKK"]
            )
            for scenario in evaluation["scenarios"]
        },
        "out_of_sample_scenarios": [
            {
                "id": int(scenario["id"]),
                "probability": float(scenario["probability"]),
                "theta": scenario["theta"],
            }
            for scenario in evaluation["scenarios"]
        ],
        "out_of_sample_scenario_settings": {
            "uncertain_quantities": ["profile"],
            "mode": "aligned",
        },
        "out_of_sample_cap_violation_probability":
            evaluation["probability_of_capacity_exceedance"],

        "maximum_follower_cost_error_DKK": max_cost_error,
        "maximum_duality_error_DKK": max_duality_error,
        "maximum_exchange_difference_kW": max_exchange_difference,

        "solver_status": result["solver_status"],
        "solver_status_name": solver_status_name,
        "mip_gap": result["mip_gap"],
        "runtime_seconds": result["runtime_seconds"],
        "time_limit_seconds": result["time_limit_seconds"],

        "scenarios": [
            {
                "id": s["id"],
                "probability": s["probability"],
                "theta": s["theta"],
            }
            for s in scenarios
        ],
        "expected_budget_balance": expected_bb,
        "expected_manager_surplus_DKK": result["expected_manager_surplus_DKK"],
        "expected_individual_rationality": expected_ir,
        "maximum_expected_ir_violation_DKK": max_ir_violation,
        "risk_weight": result["risk_weight"],
        "cvar_alpha": result["cvar_alpha"],
        "in_sample_cvar_DKK": result["cvar_cost_DKK"],
        "risk_adjusted_objective_DKK": result["risk_adjusted_objective_DKK"],
        "chance_epsilon": result["chance_epsilon"],
        "chance_violation_indicators": result["chance_violation_indicators"],
        "chance_allowed_probability": result["chance_allowed_probability"],
        "chance_actual_violation_probability":
            result["chance_actual_violation_probability"],
        "chance_constraint_satisfied":
            result["chance_constraint_satisfied"],
    }

    result_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8"
    )

    print(f"\nResults saved to: {result_path}")

    return result



def _q3_saved_runs(output_dir, runs):
    """Load stochastic result JSONs, retaining runs without an incumbent."""
    directory = Path(output_dir) / 'Q3' / 'stochastic'
    files = sorted(directory.glob('*.json'))
    by_name = {path.stem: path for path in files}
    if runs is not None:
        missing = set(runs) - set(by_name)
        if missing:
            raise FileNotFoundError(f'Q3 result files not found in {directory}: {sorted(missing)}')
        files = [by_name[name] for name in runs]
    return [(path, json.loads(path.read_text(encoding='utf-8'))) for path in files]


def _q3_write_table(path, rows):
    if not rows:
        raise ValueError(f'Cannot write empty Q3 table: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_q3_postprocessing(
    community,
    output_dir,
    *,
    runs=None,
    response_mode="independent",
    optimal_face_tolerance_DKK=1e-6,
):
    """Evaluate saved prices on common OOS scenarios and response methods."""
    directory = Path(output_dir) / 'Q3' / 'postprocessing'
    scenarios = prepare_q3_scenarios(community, n=100, seed=999)
    identity = _q3_warm_start_identity(community, scenarios, 100, 999)
    legacy_metadata = directory / 'evaluation_metadata.json'
    if legacy_metadata.exists():
        old = json.loads(legacy_metadata.read_text(encoding='utf-8'))
        if old.get('scenario_identity') != identity:
            raise ValueError('Existing postprocessing uses different scenarios or community data')
    metadata_path = directory / f'evaluation_metadata_{response_mode}.json'
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding='utf-8'))
        if old.get('scenario_identity') != identity:
            raise ValueError('Existing postprocessing uses different scenarios or community data')
    stochastic = _q3_saved_runs(output_dir, runs)
    revised = [(path, data) for path, data in stochastic if data.get('soft_ir_mode')]
    if revised:
        if runs is None:
            stochastic = revised
        elif len(revised) != len(stochastic):
            raise ValueError('Choose soft Model I runs for the financially matched comparison')
        baseline_path = _q3_stochastic_result_path(output_dir, 'RN_expected_BB_soft_I_expected', 1, 1, None)
        baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
        if (not baseline.get('solution_available') or baseline.get('soft_ir_mode') != 'expected'
                or baseline.get('ir_benchmark') != 'I' or not baseline.get('expected_budget_balance')
                or baseline.get('in_sample_count') != 1 or baseline.get('in_sample_seed') != 1):
            raise ValueError('A feasible nominal Model I soft-IR baseline is required')
        if any(data.get('ir_benchmark') != 'I' or not data.get('expected_budget_balance')
               or data.get('in_sample_seed') != 1 for _, data in stochastic):
            raise ValueError('Matched fits require Model I, expected BB, and training seed 1')
        strategies = [('Deterministic_DP', baseline['prices_DKK_per_kWh'], baseline_path, baseline)]
        stochastic = [(path, data) for path, data in stochastic if path != baseline_path]
    else:
        dp_path = Path(output_dir) / 'DP' / 'cap_only.json'
        dp = json.loads(dp_path.read_text(encoding='utf-8'))
        prices = [row['dp_internal_price_DKK_per_kWh'] for row in sorted(dp['hourly'], key=lambda row: row['hour'])]
        strategies = [('Deterministic_DP', prices, dp_path, None)]
    for path, data in stochastic:
        if not data.get('solution_available'):
            print(f'{path.stem}: no feasible incumbent; skipping evaluation')
            continue
        if data.get('out_of_sample_count') != 100 or data.get('out_of_sample_seed') != 999:
            raise ValueError(f'{path.name}: saved OOS settings do not match 100 scenarios, seed 999')
        saved = data.get('out_of_sample_scenarios')
        if saved is not None:
            generated = [{'id': int(s['id']), 'probability': float(s['probability']), 'theta': s['theta']} for s in scenarios]
            if _canonical_q3_value(saved) != _canonical_q3_value(generated):
                raise ValueError(f'{path.name}: saved OOS scenarios differ from generated scenarios')
        strategies.append((path.stem, data.get('prices_DKK_per_kWh'), path, data))
    n = community.members[0].n_hours
    for name, vector, _, _ in strategies:
        a = np.asarray(vector, dtype=float)
        if a.shape != (n,) or not np.all(np.isfinite(a)):
            raise ValueError(f'{name}: expected {n} finite hourly prices')
    reference = calculate_q3_reference_costs(community, scenarios)
    source_members = {s['id']: {m.consumer_id: m for m in s['members']} for s in scenarios}
    summary = []
    methods = []
    if response_mode in {"independent", "both", "all"}:
        methods.append("independent")
    if response_mode in {"optimistic", "both", "all"}:
        methods.append("optimistic")
    if response_mode in {"pessimistic", "all"}:
        methods.append("pessimistic")
    price_sources = {}
    for name, vector, source, saved in strategies:
        price_sources[name] = str(source)
        evaluation = evaluate_fixed_prices_under_uncertainty(
            community,
            np.asarray(vector),
            scenarios,
            response_mode=response_mode,
            optimal_face_tolerance_DKK=optimal_face_tolerance_DKK,
            evaluation_context=name,
        )
        for method in methods:
            scenario_rows, hourly_rows, member_rows, member_hourly = [], [], [], []
            for scenario in evaluation['scenarios']:
                response_data = scenario['responses'][method]
                sid = scenario['id']
                prob = scenario['probability']
                c = response_data['community']
                base = {
                    'strategy': name,
                    'response_mode': method,
                    'scenario_id': sid,
                    'probability': prob,
                }
                account = response_data['manager_accounting']
                scenario_rows.append({
                    **base,
                    'total_community_objective_DKK': c['total_objective_DKK'],
                    **c['objective_components_DKK'],
                    'daily_import_kWh': c['daily_import_kWh'],
                    'daily_export_kWh': c['daily_export_kWh'],
                    'peak_community_import_kW': c['peak_community_import_kW'],
                    'capacity_exceedance_kWh': c['capacity_exceedance_kWh'],
                    'maximum_capacity_exceedance_kW': c['maximum_capacity_exceedance_kW'],
                    'congested_hours': c['congested_hours'],
                    'capacity_violated': not c['capacity_satisfied'],
                    'solver_objective_DKK': response_data.get('solver_objective_DKK'),
                    'solver_status': response_data.get('solver_status'),
                    'runtime_seconds': response_data.get('runtime_seconds'),
                    'best_objective_bound_DKK':
                        response_data.get('best_objective_bound_DKK'),
                    'mip_gap': response_data.get('mip_gap'),
                    'optimal_face_tolerance_DKK':
                        response_data.get('optimal_face_tolerance_DKK'),
                    'optimality_proven': response_data.get('optimality_proven'),
                    'independent_minus_optimistic_cost_DKK':
                        scenario.get('independent_minus_optimistic_cost_DKK'),
                    'pessimistic_minus_independent_cost_DKK':
                        scenario.get('pessimistic_minus_independent_cost_DKK'),
                    'pessimistic_minus_optimistic_cost_DKK':
                        scenario.get('pessimistic_minus_optimistic_cost_DKK'),
                    'tie_breaking_cost_range_DKK':
                        scenario.get('tie_breaking_cost_range_DKK'),
                    **account,
                })
                for t in range(n):
                    hourly_rows.append({
                        **base,
                        'hour': t + 1,
                        'internal_price_DKK_per_kWh': float(vector[t]),
                        'day_ahead_price_DKK_per_kWh': float(community.energy_price[t]),
                        'community_import_kW': c['community_import_kW'][t],
                        'community_export_kW': c['community_export_kW'][t],
                        'community_net_exchange_kW': c['community_net_exchange_kW'][t],
                        'capacity_limit_kW': c['capacity_limit_kW'][t],
                        'capacity_exceedance_kW': c['capacity_exceedance_kW'][t],
                        'capacity_violated': bool(
                            c['capacity_exceedance_kW'][t] > evaluation['tolerance']
                        ),
                    })
                for cid, metrics in response_data['members'].items():
                    member = source_members[sid][cid]
                    schedule = response_data['member_results'][cid]
                    gain = reference[sid][cid] - metrics['total_member_objective_DKK']
                    attributes = {
                        'consumer_id': cid,
                        'archetype': member.archetype,
                        'has_pv': member.has_pv,
                        'has_battery': member.has_battery,
                    }
                    member_rows.append({
                        **base,
                        **attributes,
                        **metrics,
                        'reference_cost_DKK': reference[sid][cid],
                        'gain_vs_I_DKK': gain,
                        'individual_rationality': gain >= -1e-5,
                    })
                    for t in range(n):
                        member_hourly.append({
                            **base,
                            **attributes,
                            'hour': t + 1,
                            'reference_load_kW': member.reference_load[t],
                            'actual_load_kW': schedule.load_kW[t],
                            'pv_generation_kW': schedule.pv_kW[t],
                            'battery_charge_kW':
                                schedule.charge_kW[t] if member.has_battery else 0,
                            'battery_discharge_kW':
                                schedule.discharge_kW[t] if member.has_battery else 0,
                            'battery_soc_kWh':
                                schedule.soc_kWh[t] if member.has_battery else '',
                            'net_exchange_kW': schedule.net_exchange_kW[t],
                            'absolute_load_deviation_kW': schedule.deviation_kW[t],
                        })
            expected = [
                len(scenarios),
                len(scenarios) * n,
                len(scenarios) * len(community.members),
                len(scenarios) * len(community.members) * n,
            ]
            tables = [scenario_rows, hourly_rows, member_rows, member_hourly]
            if [len(table) for table in tables] != expected:
                raise ValueError(f'{name} {method}: unexpected Q3 table dimensions')
            method_dir = directory / name / method
            for filename, rows in zip(
                ('scenario_metrics.csv', 'hourly_metrics.csv',
                 'member_metrics.csv', 'member_hourly_metrics.csv'),
                tables,
            ):
                _q3_write_table(method_dir / filename, rows)
            metrics = evaluation['responses'][method]
            cost = metrics['expected_community_objective_DKK']
            previous = (
                None
                if saved is None or method != 'independent'
                else saved.get('out_of_sample_expected_cost_DKK')
            )
            difference = None if previous is None else cost - previous
            print(
                f'{name} ({method}): OOS cost {cost:.6f} DKK; '
                f'difference from saved: {difference}'
            )
            summary.append({
                'strategy': name,
                'response_mode': method,
                'expected_community_objective_DKK': cost,
                'community_cost_CVaR95_DKK': float(np.mean(sorted(
                    row['total_community_objective_DKK'] for row in scenario_rows
                )[-5:])),
                'manager_deficit_probability': float(sum(
                    row['probability'] for row in scenario_rows if row['manager_surplus_DKK'] < -1e-5
                )),
                'saved_oos_cost_DKK': previous,
                'difference_DKK': difference,
                'expected_capacity_exceedance_kWh':
                    metrics['expected_capacity_exceedance_kWh'],
                'capacity_violation_probability':
                    metrics['probability_of_capacity_exceedance'],
                'expected_independent_minus_optimistic_cost_DKK':
                    evaluation['expected_independent_minus_optimistic_cost_DKK'],
                'expected_pessimistic_minus_independent_cost_DKK':
                    evaluation['expected_pessimistic_minus_independent_cost_DKK'],
                'expected_pessimistic_minus_optimistic_cost_DKK':
                    evaluation['expected_pessimistic_minus_optimistic_cost_DKK'],
                'expected_tie_breaking_cost_range_DKK':
                    evaluation['expected_tie_breaking_cost_range_DKK'],
                'total_solver_runtime_seconds':
                    metrics.get('total_solver_runtime_seconds'),
            })
    _q3_write_table(directory / f'summary_metrics_{response_mode}.csv', summary)
    metadata_path.write_text(json.dumps({
        'scenario_identity': identity,
        'scenario_count': len(scenarios),
        'seed': 999,
        'ir_benchmark': 'I',
        'response_mode': response_mode,
        'optimal_face_tolerance_DKK': optimal_face_tolerance_DKK,
        'price_source': price_sources,
        'sources': price_sources,
        'prices_DKK_per_kWh': {
            name: list(vector) for name, vector, _, _ in strategies
        },
    },
                                        indent=2, allow_nan=False) + '\n', encoding='utf-8')


def run_q3_report_plots(output_dir, figure_dir):
    """Rebuild the report figures from the common test sample."""
    from src.plotting import plot_q3_member_losses, plot_q3_report_overview

    root = Path(output_dir) / "Q3" / "postprocessing"
    metadata = [
        json.loads(path.read_text(encoding="utf-8"))
        for mode in ("both", "all")
        if (path := root / f"evaluation_metadata_{mode}.json").is_file()
    ]
    report_cases = set(Q3_REPORT_CASES.values())
    if not metadata or any(
        (record.get("scenario_count"), record.get("seed"), record.get("ir_benchmark")) != (100, 999, "I")
        or record.get("scenario_identity") != metadata[0].get("scenario_identity")
        or not report_cases.issubset(record.get("prices_DKK_per_kWh", {}))
        for record in metadata
    ):
        raise ValueError("Report figures require a joint replay of the four fits on 100 seed-999 test days against Model I")

    def read_rows(case, mode, table):
        path = root / Q3_REPORT_CASES[case] / mode / f"{table}_metrics.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    series = {}
    common_weights = None
    for case in Q3_REPORT_CASES:
        for mode in ("optimistic", "independent"):
            rows = read_rows(case, mode, "scenario")
            weights = q3_scenario_weights(rows)
            if common_weights is None:
                common_weights = weights
            if weights != common_weights or len(weights) != 100 or not np.allclose(list(weights.values()), .01):
                raise ValueError(f"{case} / {mode} must use the same 100 equally weighted test days")
            for field in ("total_community_objective_DKK", "congestion_penalty_DKK", "manager_surplus_DKK"):
                if not np.all(np.isfinite([float(row[field]) for row in rows])):
                    raise ValueError(f"{case} / {mode}: {field} contains nonfinite values")
            series[case, mode] = rows

    expected, scenario = (
        q3_mean_member_losses(read_rows(case, "optimistic", "member"), common_weights)
        for case in ("Risk-neutral", "Scenario-wise IR")
    )
    if expected.keys() != scenario.keys():
        raise ValueError("Both IR cases must describe the same members")
    plot_q3_report_overview(series, figure_dir)
    plot_q3_member_losses(expected, scenario, figure_dir)


def run_q3_saved_plots(output_dir, *, runs=None, plot_scope='postprocessing',
                       scenario_count=5, seed=1):
    """Generate available Q3 figures from saved CSV/JSON; do not solve models."""
    from src.plotting import (plot_q3_implementation_gap, plot_q3_cost_distribution,
        plot_q3_manager_surplus, plot_q3_import_profiles, plot_q3_congestion_heatmap,
        plot_q3_cost_breakdown, load_q3_response_plot_data,
        plot_q3_response_cost_decomposition, plot_q3_response_import_profiles,
        plot_q3_response_cost_distribution, plot_q3_response_manager_surplus)

    folder = Path(output_dir) / 'Q3' / 'postprocessing'
    figures = Path(output_dir) / 'Q3' / 'figures'
    if plot_scope == 'report':
        if runs:
            raise ValueError('Report figures require the four named report fits')
        run_q3_report_plots(output_dir, figures / 'report')
        return
    if plot_scope not in ('postprocessing', 'fixed-price-responses', 'all'):
        raise ValueError(f'Unsupported Q3 plot scope: {plot_scope}')
    if plot_scope == 'fixed-price-responses' and runs:
        raise ValueError('--q3-runs cannot be combined with fixed-price response plots')
    if plot_scope in ('fixed-price-responses', 'all'):
        evaluation_dir = (
            Path(output_dir) / 'Q3' / 'fixed_price'
            / f'uncertain_N{scenario_count}_seed{seed}'
        )
        response_data = load_q3_response_plot_data(evaluation_dir)
        settings = response_data['settings']
        if int(settings['scenario_count']) != scenario_count or int(settings['seed']) != seed:
            raise ValueError(
                f'{evaluation_dir}: scenario count or seed does not match the requested plot settings'
            )
        response_figures = figures / 'fixed_price' / evaluation_dir.name
        plot_q3_response_cost_decomposition(response_data, response_figures)
        plot_q3_response_import_profiles(response_data, response_figures)
        plot_q3_response_cost_distribution(response_data, response_figures)
        plot_q3_response_manager_surplus(response_data, response_figures)
    if plot_scope == 'fixed-price-responses':
        return

    saved = _q3_saved_runs(output_dir, runs)
    revised = [(path, data) for path, data in saved if data.get('soft_ir_mode')]
    if revised and runs is None:
        saved = revised
    labels = {'Deterministic_DP': 'Deterministic'}
    nominal = 'RN_expected_BB_soft_I_expected_N1_seed1'
    comparison = []
    for path, data in saved:
        if not data.get('solution_available'):
            continue
        if data.get('soft_ir_mode'):
            n = data['in_sample_count']
            if path.stem == nominal:
                label = 'Deterministic'
            elif data.get('risk_weight', 0) > 0:
                label = f"CVaR {data['risk_weight']:g}, N={n}"
            elif data['soft_ir_mode'] == 'scenario':
                label = f'Day-level IR, N={n}'
            else:
                label = f'Risk-neutral, N={n}'
        else:
            label = path.stem
        labels[path.stem] = label
        comparison.append({**data, 'strategy': label})
    if comparison:
        plot_q3_implementation_gap(comparison, figures)
    scenarios, hourly = {}, {}
    names = ['Deterministic_DP'] + [
        path.stem for path, data in saved if data.get('solution_available') and path.stem != nominal
    ]
    for name in names:
        method_paths = [
            (method, folder / name / method)
            for method in ('independent', 'optimistic', 'pessimistic')
        ]
        available = [(method, path) for method, path in method_paths if path.is_dir()]
        if not available:
            available = [('', folder / name)]
        for method, method_path in available:
            scenario_path = method_path / 'scenario_metrics.csv'
            hourly_path = method_path / 'hourly_metrics.csv'
            strategy = labels[name]
            label = f'{strategy} ({method})' if method else strategy
            if not scenario_path.is_file() or not hourly_path.is_file():
                print(
                    f'{label}: detailed postprocessing CSVs missing; '
                    'skipping detailed figures for this run'
                )
                continue
            with scenario_path.open(encoding='utf-8', newline='') as stream:
                scenarios[label] = list(csv.DictReader(stream))
            with hourly_path.open(encoding='utf-8', newline='') as stream:
                hourly[label] = list(csv.DictReader(stream))
    if scenarios:
        plot_q3_cost_distribution(scenarios, figures)
        plot_q3_manager_surplus(scenarios, figures)
        plot_q3_cost_breakdown(scenarios, figures)
        plot_q3_import_profiles(hourly, figures)
        plot_q3_congestion_heatmap(hourly, figures)
    else:
        print('No detailed Q3 results found; run --q3-postprocess first for OOS figures.')


if __name__ == "__main__":
    main()
