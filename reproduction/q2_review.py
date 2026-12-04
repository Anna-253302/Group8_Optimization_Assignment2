"""Reproduce the fixed-dispatch price study and audit the nominal BB checkpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.sparse import vstack


CAP_FACTORS = (1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 6.0)
PRICE_TOLERANCE = 1e-7
AUDIT_TOLERANCE = 1e-6
NOMINAL_FIT = "Q3/stochastic/RN_expected_BB_soft_I_expected_N1_seed1"


def solve_continuous_model(model):
    """Solve the same generated LP in HiGHS without a full-size Gurobi solve."""
    model.update()
    if model.IsMIP or model.IsQP:
        raise ValueError("The fixed-dispatch audit expects a continuous linear model")
    variables = model.getVars()
    constraints = model.getConstrs()
    matrix = model.getA().tocsr()
    right = np.asarray(model.getAttr("RHS", constraints))
    senses = np.asarray(model.getAttr("Sense", constraints))
    equal, le, ge = senses == "=", senses == "<", senses == ">"
    result = linprog(
        model.getAttr("Obj", variables),
        A_eq=matrix[equal], b_eq=right[equal],
        A_ub=vstack((matrix[le], -matrix[ge])),
        b_ub=np.concatenate((right[le], -right[ge])),
        bounds=[(var.LB, var.UB) for var in variables],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result


def expressions_at(expressions, values):
    return np.array([
        expr.getConstant() + sum(
            expr.getCoeff(i) * values[expr.getVar(i).index] for i in range(expr.size())
        )
        for expr in expressions
    ])


def read_dispatch(problem, values):
    """Read signed member exchanges, local costs and the metered external bill."""
    exchange = np.array([
        expressions_at([block.net_exchange[t] for t in problem.T], values)
        for block in problem.blocks.values()
    ])
    local = expressions_at([
        block.physical_cost + block.disutility_cost for block in problem.blocks.values()
    ], values)
    cost = expressions_at([problem.model.getObjective()], values)[0]
    return exchange, local, float(cost - local.sum())


def supporting_prices(exchange, local, external, outside, bounds, members, solve_member):
    """Find the surplus range, then minimize Model I shortfall under exact BB.

    An alternative follower optimum gives a valid inequality on prices.
    A candidate that passes independent follower checks attains the master LP
    bound over the full supporting-price set.
    """
    hours = exchange.shape[1]
    aggregate = exchange.sum(axis=0)
    cuts, rhs = [], []

    def optimize(direction, *, balance=False, shortfall=False):
        dimensions = len(members) if shortfall else 0
        objective = np.r_[direction, np.ones(dimensions)]
        limits = bounds + [(0, None)] * dimensions
        for _ in range(160):
            matrix = [np.r_[cut, np.zeros(dimensions)] for cut in cuts]
            right = list(rhs)
            if shortfall:
                matrix.extend(np.c_[exchange, -np.eye(len(members))])
                right.extend(outside - local)
            optimum = linprog(
                objective, A_ub=matrix or None, b_ub=right or None,
                A_eq=[np.r_[aggregate, np.zeros(dimensions)]] if balance else None,
                b_eq=[external] if balance else None, bounds=limits, method="highs",
                options={"primal_feasibility_tolerance": 1e-8},
            )
            if optimum.status == 2:
                return None
            if not optimum.success:
                raise RuntimeError(optimum.message)
            price = optimum.x[:hours]
            bills = exchange @ price + local
            previous_count = len(cuts)
            for i, member in enumerate(members):
                best = solve_member(member, price)
                if bills[i] - best.objective_DKK > PRICE_TOLERANCE:
                    alternative_local = best.objective_DKK - best.net_exchange_kW @ price
                    cuts.append(exchange[i] - best.net_exchange_kW)
                    rhs.append(alternative_local - local[i])
            if len(cuts) == previous_count:
                surplus = float(aggregate @ price - external)
                losses = dict(zip((m.consumer_id for m in members), np.maximum(bills - outside, 0).tolist()))
                return {"prices": price.tolist(), "surplus": surplus, "losses": losses}
        raise RuntimeError("The supporting-price cut loop did not converge")

    low, high = optimize(aggregate), optimize(-aggregate)
    if low is None or high is None:
        raise RuntimeError("The centralized dispatch has no supporting price")
    soft = optimize(np.zeros(hours), balance=True, shortfall=True)
    return low, high, soft


def selected_c_dispatch(case):
    """Reproduce the selected Model C optimum and its supporting prices."""
    from src.model import CommunityModel

    problem = CommunityModel(case, model_type="C").build()
    try:
        solution = solve_continuous_model(problem.model)
        exchange, local, external = read_dispatch(problem, solution.x)
        equalities = [row.ConstrName for row in problem.model.getConstrs() if row.Sense == "="]
        duals = dict(zip(equalities, solution.eqlin.marginals, strict=True))
        price = np.array([duals[problem.balance_constraints[t].ConstrName] for t in problem.T])
        return exchange, local, external, price
    finally:
        problem.model.dispose()


def community_case(community, price, exchange, bills, cost, outside):
    """Build the report's shared plotting and fixed-price replay payload."""
    discount = 1 - community.contract.tariff_discount_ratio
    buy = community.energy_price + discount * community.import_tariff
    sell = community.energy_price - discount * community.export_tariff
    cap = community.contract.capacity_limit_kW
    imports, exports = np.maximum(exchange, 0), np.maximum(-exchange, 0)
    excess = np.maximum(imports - cap, 0)
    return {
        "summary": {
            "community": community.community,
            "day": community.day,
            "objectives_DKK": {"DP": float(cost)},
            "manager_surplus_DKK": float(sum(bills.values()) - cost),
            "peak_import_kW": float(imports.max()),
            "exceedance_kWh": float(excess.sum()),
        },
        "hourly": [
            {"hour": t + 1, "dp_internal_price_DKK_per_kWh": float(price[t]),
             "dp_import_kW": float(imports[t]), "dp_export_kW": float(exports[t]),
             "discounted_import_price_DKK_per_kWh": float(buy[t]),
             "discounted_export_price_DKK_per_kWh": float(sell[t]), "cap_kW": float(cap[t])}
            for t in range(len(cap))
        ],
        "members": [
            {"consumer_id": member.consumer_id, "slope_class": member.slope_class,
             "has_pv": member.has_pv, "has_battery": member.has_battery,
             "settled_cost_DP_DKK": bills[member.consumer_id],
             "gain_vs_I_DKK": outside[member.consumer_id] - bills[member.consumer_id]}
            for member in community.members
        ],
    }


def replay_balanced_prices(community, prices):
    """Reconstruct a balanced response between two individually optimal schedules."""
    from src.model import CommunityModel, dp_price_bounds, solve_fixed_price_member

    lower, upper = dp_price_bounds(community)
    if any(not lower[t] - 1e-8 <= price <= upper[t] + 1e-8 for t, price in enumerate(prices)):
        raise ValueError("The BB checkpoint prices are outside the contract's bounds")
    members = [solve_fixed_price_member(member, prices) for member in community.members]
    minimum_bills = np.array([member.objective_DKK for member in members])
    model = CommunityModel(community, model_type="C").build()
    try:
        for block, minimum in zip(model.blocks.values(), minimum_bills, strict=True):
            bill = block.physical_cost + block.disutility_cost + sum(
                prices[t] * block.net_exchange[t] for t in model.T
            )
            model.model.addConstr(bill <= minimum + 1e-8)
        exchange, local, _ = read_dispatch(model, solve_continuous_model(model.model).x)
    finally:
        model.model.dispose()
    independent_exchange = np.array([member.net_exchange_kW for member in members])
    independent_local = minimum_bills - independent_exchange @ prices
    discount = 1 - community.contract.tariff_discount_ratio
    buy = community.energy_price + discount * community.import_tariff
    sell = community.energy_price - discount * community.export_tariff
    cap = community.contract.capacity_limit_kW
    penalty = community.contract.penalty_DKK_per_kWh

    def outcomes(weight):
        schedules = (1 - weight) * exchange + weight * independent_exchange
        local_cost = (1 - weight) * local + weight * independent_local
        net = schedules.sum(axis=0)
        imports, exports = np.maximum(net, 0), np.maximum(-net, 0)
        cost = buy @ imports - sell @ exports + penalty * np.maximum(imports - cap, 0).sum() + local_cost.sum()
        return net, schedules @ prices + local_cost, cost

    def surplus(weight):
        _, bills, cost = outcomes(weight)
        return bills.sum() - cost

    weight = 0.0 if abs(surplus(0.0)) <= AUDIT_TOLERANCE else brentq(surplus, 0.0, 1.0)
    net, bills, cost = outcomes(weight)
    if max(abs(bills.sum() - cost), np.max(abs(bills - minimum_bills))) > AUDIT_TOLERANCE:
        raise RuntimeError("The replay is inconsistent with budget balance or individual optimality")
    return net, dict(zip(community.member_ids, bills, strict=True)), cost


def write_rows(path, rows):
    """Save report table rows with stable column order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-zip", required=True, type=Path)
    parser.add_argument("--output-directory", type=Path,
                        default=Path("results/base/d1/DP/report_fixed_dispatch"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data_loader import load_community, with_contract
    from src.model import (
        dp_price_bounds, follower_exchange_ranges,
        solve_fixed_price_member, solve_individual_contracts,
    )
    from src.plotting import (
        plot_dp_member_comparison, plot_dp_price_dispatch, plot_dp_response_ranges,
    )

    community = load_community("base", day="d1")
    rows = []
    for factor in CAP_FACTORS:
        case = with_contract(community, cap_factor=factor)
        exchange, local, external, c_prices = selected_c_dispatch(case)
        individual = solve_individual_contracts(case)
        outside = {cid: individual[cid].objective_DKK for cid in case.member_ids}
        costs = np.array(list(outside.values()))
        lower, upper = dp_price_bounds(case)
        bounds = [(lower[t], upper[t]) for t in sorted(lower)]
        low, high, soft = supporting_prices(
            exchange, local, external, costs, bounds, case.members, solve_fixed_price_member,
        )
        if factor == community.contract.capacity_limit_daily_energy_factor:
            model_i = outside
            base_prices = c_prices
            bills = dict(zip(case.member_ids, exchange @ c_prices + local, strict=True))
            c_case = community_case(
                case, c_prices, exchange.sum(axis=0), bills, external + local.sum(), outside,
            )
        if factor == 1.0:
            tight_case, tight_outside = case, outside
        rows.append({
            "cap_factor": factor,
            "peak_import_kW": float(np.maximum(exchange.sum(axis=0), 0).max()),
            "centralized_cost_DKK": float(external + local.sum()),
            "individual_contract_cost_DKK": float(costs.sum()),
            "external_bill_DKK": external,
            "minimum_surplus": low, "maximum_surplus": high,
            "minimum_shortfall_if_balanced": soft,
        })

    checkpoint = json.loads(Path(__file__).with_name("q2_bb_checkpoint.json").read_text())
    prices = np.asarray(checkpoint["prices_DKK_per_kWh"])
    net, bills, cost = replay_balanced_prices(community, prices)
    if abs(cost - checkpoint["in_sample_expected_cost_DKK"]) > AUDIT_TOLERANCE:
        raise RuntimeError("The nominal BB replay failed the saved-checkpoint audit")
    bb_case = community_case(community, prices, net, bills, cost, model_i)
    prices = np.asarray(checkpoint["tight_cap_prices_DKK_per_kWh"])
    net, bills, cost = replay_balanced_prices(tight_case, prices)
    if abs(cost - checkpoint["tight_cap_witness_cost_DKK"]) > AUDIT_TOLERANCE:
        raise RuntimeError("The tight-cap BB replay failed the saved-witness audit")
    tight_bb = community_case(tight_case, prices, net, bills, cost, tight_outside)
    with ZipFile(args.results_zip) as archive:
        nominal = json.loads(archive.read(f"{NOMINAL_FIT}.json"))
        raw_solution = archive.read(f"{NOMINAL_FIT}.sol")
    if hashlib.sha256(raw_solution).hexdigest() != nominal["solution_file_sha256"]:
        raise ValueError("The nominal soft-IR solution does not match the saved record")
    values = {}
    for line in raw_solution.decode().splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split()
            values[key] = float(value)
    nominal_prices = np.array(nominal["prices_DKK_per_kWh"])
    net = np.array([
        values[f"import_s0[{t}]"] - values[f"export_s0[{t}]"]
        for t in range(len(nominal_prices))
    ])
    nominal_bills = {
        m.consumer_id: solve_fixed_price_member(m, nominal_prices).objective_DKK
        for m in community.members
    }
    nominal_cost = nominal["in_sample_expected_cost_DKK"]
    if abs(sum(nominal_bills.values()) - nominal_cost) > 1e-5:
        raise RuntimeError("The nominal soft-IR result failed the budget check")
    soft_case = community_case(community, nominal_prices, net, nominal_bills, nominal_cost, model_i)

    ranges = []
    for member, cost_row in zip(community.members, c_case["members"], strict=True):
        response = follower_exchange_ranges(member, base_prices)
        if abs(response[0]["optimal_bill_DKK"] - cost_row["settled_cost_DP_DKK"]) > 1e-5:
            raise RuntimeError(f"{member.consumer_id}: C schedule is not optimal at its supporting prices")
        ranges.extend(response)
    folder = args.output_directory
    folder.mkdir(parents=True, exist_ok=True)
    cases = {"cap_only": c_case, "BB": bb_case, "soft_IR": soft_case}
    for name, result in cases.items():
        (folder / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "q2_review_results.json").write_text(json.dumps({
        "fixed_dispatch_study": rows,
        "nominal_bb_mip_gap": checkpoint["mip_gap"],
        "nominal_shortfall_ceiling_DKK": nominal["priority_results"]["shortfall_ceiling_DKK"],
        "tight_cap_bb_witness": tight_bb,
    }, indent=2) + "\n")
    write_rows(folder / "q2_fixed_dispatch.csv", [
        {
            "cap_factor": row["cap_factor"],
            "peak_import_kW": row["peak_import_kW"],
            "centralized_cost_DKK": row["centralized_cost_DKK"],
            "individual_contract_cost_DKK": row["individual_contract_cost_DKK"],
            "minimum_surplus_DKK": row["minimum_surplus"]["surplus"],
            "maximum_surplus_DKK": row["maximum_surplus"]["surplus"],
            "minimum_shortfall_if_balanced_DKK": (
                None if row["minimum_shortfall_if_balanced"] is None
                else sum(row["minimum_shortfall_if_balanced"]["losses"].values())
            ),
        }
        for row in rows
    ])
    write_rows(folder / "q2_base_comparison.csv", [
        {
            "variant": name,
            "cost_DKK": result["summary"]["objectives_DKK"]["DP"],
            "surplus_DKK": result["summary"]["manager_surplus_DKK"],
            "positive_loss_vs_I_DKK": sum(max(0, -row["gain_vs_I_DKK"]) for row in result["members"]),
            "members_losing_vs_I": sum(row["gain_vs_I_DKK"] < -1e-5 for row in result["members"]),
            "peak_import_kW": result["summary"]["peak_import_kW"],
            "exceedance_kWh": result["summary"]["exceedance_kWh"],
        }
        for name, result in cases.items()
    ])
    write_rows(folder / "q2_response_ranges.csv", ranges)
    plot_dp_price_dispatch(cases, folder, stem="q2_matched_price_dispatch")
    plot_dp_member_comparison(cases, folder)
    plot_dp_response_ranges(ranges, c_case["hourly"], folder)
    print(f"Q2 report tables, figures and fixed-price inputs saved to {folder}")


if __name__ == "__main__":
    main()
