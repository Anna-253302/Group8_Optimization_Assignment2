"""Assignment 2 consumer optimization building blocks and models R, I, C and DP.

Adapted from Assignment 1 FlexibleConsumerModel: physical balance, PV,
linear absolute-deviation disutility, daily energy and cyclic battery SoC.

R is independent member LPs, with no DSO contract in the objective.
All hourly power values are average kW over one-hour intervals (numerically kWh).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Literal

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .data_loader import CommunityData, InputData

# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

@dataclass(frozen=True)
class ModelConfiguration:
    """Contract and metering configuration for Models R, I and C and dynamic pricing (DP)."""

    model_type: Literal["R", "I", "C" , "DP"]

    tariff_discount: float

    metering: Literal["individual", "community"]

    capacity_contract: Literal["none", "individual", "community"]

    # Question 2: optional pricing requirements
    budget_balance: bool = False
    individual_rationality: bool = False


def get_model_configuration(
    community: CommunityData,
    model_type: str,
    *,
    budget_balance: bool = False,
    individual_rationality: bool = False,
) -> ModelConfiguration:
    """Return the configuration corresponding to the selected model."""
    if budget_balance and model_type != 'DP':
        raise ValueError('Budget balance is only supported for Model DP')
    if individual_rationality and model_type != 'DP':
        raise ValueError('Individual rationality is only supported for Model DP')
    if individual_rationality and not budget_balance:
        raise ValueError('Individual rationality requires Budget Balance')

    beta = float(community.contract.tariff_discount_ratio)

    configurations = {
        "R": ModelConfiguration(
            model_type="R",
            tariff_discount=0.0,
            metering="individual",
            capacity_contract="none",
        ),
        "I": ModelConfiguration(
            model_type="I",
            tariff_discount=beta,
            metering="individual",
            capacity_contract="individual",
        ),
        "C": ModelConfiguration(
            model_type="C",
            tariff_discount=beta,
            metering="community",
            capacity_contract="community",
        ),
        "DP": ModelConfiguration(
            model_type="DP",
            tariff_discount=beta,
            metering="community",
            capacity_contract="community",
            budget_balance=budget_balance,
            individual_rationality=individual_rationality,
        ),
    }

    if model_type not in configurations:
        raise ValueError(f"Unknown model type: {model_type}")

    return configurations[model_type]


@dataclass
class ConsumerBlock:
    """Variables and objective expressions for one member inside any Gurobi model."""
    member: InputData
    variables: dict[str, Any]
    constraints: dict[str, Any]
    physical_cost: gp.LinExpr
    disutility_cost: gp.LinExpr
    net_exchange: dict[int, gp.LinExpr]


def add_consumer_constraints(
    model: gp.Model,
    member: InputData,
    *,
    terminal_soc: str = "cyclic",
    prefix: str = "",
    explicit_load_bounds: bool = True,
) -> ConsumerBlock:
    """Add one member's Assignment 1 LP constraints to an EXISTING model.

    No external grid purchase variables are created here: net_exchange[t]
    is the member's load + charging - PV - discharging. R/I/C can use
    that expression with different external-meter and payment structures.

    terminal_soc='cyclic' requires SoC[24] == SoC[0].
    terminal_soc='free' leaves final SoC unconstrained (not recommended for R).
    prefix namespaces all variables and rows for future scenario copies.
    """
    if terminal_soc not in {"cyclic", "free"}:
        raise ValueError("terminal_soc must be 'cyclic' or 'free'")
    if member.reference_load is None or member.linear_disutility is None:
        raise ValueError(f"{member.consumer_id}: linear reference load required")
    if member.min_daily_energy_kWh is None:
        raise ValueError(f"{member.consumer_id}: daily minimum energy required")
    if member.load_lower_kWh is None or member.load_upper_kWh is None:
        raise ValueError(f"{member.consumer_id}: hourly bounds required")
    n = member.n_hours
    T = range(n)
    name = f'{prefix}{member.consumer_id}'
    v: dict[str, Any] = {}
    c: dict[str, Any] = {}
    if explicit_load_bounds:
        v['load'] = model.addVars(T, lb=0, name=f'{name}_load')
    else:
        v['load'] = model.addVars(
            T, lb={t: max(0.0, float(member.load_lower_kWh[t])) for t in T},
            ub={t: float(member.load_upper_kWh[t]) for t in T}, name=f'{name}_load',
        )
    v['pv'] = model.addVars(T, lb=0, name=f'{name}_pv')
    v['deviation'] = model.addVars(T, lb=0, name=f'{name}_deviation')
    if explicit_load_bounds:
        c['load_lower'] = model.addConstrs(
            (v['load'][t] >= float(member.load_lower_kWh[t]) for t in T),
            name=f'{name}_load_lower')
        c['load_upper'] = model.addConstrs(
            (v['load'][t] <= float(member.load_upper_kWh[t]) for t in T),
            name=f'{name}_load_upper')
    c['daily_energy'] = model.addConstr(
        gp.quicksum(v['load'][t] for t in T) >= member.min_daily_energy_kWh,
        name=f'{name}_daily_energy')
    c['pv_available'] = model.addConstrs(
        (v['pv'][t] <= float(member.pv_available[t]) for t in T),
        name=f'{name}_pv_available')
    c['deviation_positive'] = model.addConstrs(
        (v['deviation'][t] >= v['load'][t] - float(member.reference_load[t]) for t in T),
        name=f'{name}_dev_pos')
    c['deviation_negative'] = model.addConstrs(
        (v['deviation'][t] >= float(member.reference_load[t]) - v['load'][t] for t in T),
        name=f'{name}_dev_neg')

    charge = {t: 0.0 for t in T}
    discharge = {t: 0.0 for t in T}
    if member.has_battery:
        v['charge'] = model.addVars(T, lb=0, ub=member.battery_max_charge_kW,
                                    name=f'{name}_charge')
        v['discharge'] = model.addVars(T, lb=0, ub=member.battery_max_discharge_kW,
                                       name=f'{name}_discharge')
        v['soc'] = model.addVars(range(n + 1), lb=0,
                                 ub=member.battery_capacity_kWh, name=f'{name}_soc')
        c['initial_soc'] = model.addConstr(
            v['soc'][0] == member.battery_initial_soc_kWh, name=f'{name}_initial_soc')
        c['soc_balance'] = model.addConstrs((
            v['soc'][t+1] == v['soc'][t]
            + member.battery_charging_efficiency * v['charge'][t]
            - v['discharge'][t] / member.battery_discharging_efficiency
            for t in T), name=f'{name}_soc_balance')
        if terminal_soc == 'cyclic':
            c['final_soc'] = model.addConstr(v['soc'][n] == v['soc'][0],
                                             name=f'{name}_final_soc')
        charge = v['charge']
        discharge = v['discharge']

    net_exchange = {
        t: v['load'][t] + charge[t] - v['pv'][t] - discharge[t]
        for t in T
    }
    physical_cost = gp.quicksum(member.pv_marginal_cost * v['pv'][t] for t in T)
    disutility_cost = gp.quicksum(member.linear_disutility * v['deviation'][t] for t in T)
    return ConsumerBlock(member, v, c, physical_cost, disutility_cost, net_exchange)


def add_consumer_kkt(model, block, prices, prefix, *, reduce_kkt=False,
                     start_dual_transfers=None):
    """Enforce optimality of one continuous consumer LP at given hourly prices.

    Only the block's variables/rows enter the follower; shared community rows
    remain upper-level constraints. For Az=b, Gz<=h use free lambda and mu>=0:
    stationarity is c + Q.T*x + A.T*lambda + G.T*mu = 0. The returned linear
    dual objective is -b.T*lambda - h.T*mu (plus any objective constants).
    Primal feasibility comes from the existing block and explicit bound slacks;
    indicators impose complementarity without user-specified big-M values.
    Scenario blocks can reuse this function with the same prices and unique prefixes.
    """
    model.update()  # Commit rows and variable bounds before inspecting the LP.

    def leaves(value):
        if isinstance(value, dict):
            for item in value.values():
                yield from leaves(item)
        else:
            yield value

    variables = {var.index: var for var in leaves(block.variables)}
    if any(var.VType != GRB.CONTINUOUS for var in variables.values()):
        raise ValueError('Consumer KKT requires continuous follower variables')
    fixed_zero = set()
    omitted_rows = set()
    implied_lbs = set()

    def omit_lower_bound(var, *transfers):
        implied_lbs.add(var.index)
        if start_dual_transfers is not None:
            start_dual_transfers[f'{prefix}{var.VarName}_lb_dual'] = tuple(
                (f'{prefix}{row.ConstrName}', fraction) for row, fraction in transfers
            )

    if reduce_kkt:
        v, c = block.variables, block.constraints
        for t in range(block.member.n_hours):
            load = v['load'][t]
            floor = c['load_lower'][t]
            if -GRB.INFINITY < load.LB <= floor.RHS:
                omit_lower_bound(load, (floor, 1.0))

            deviation = v['deviation'][t]
            if -GRB.INFINITY < deviation.LB <= 0.0:
                # The two normalized deviation rows average to -deviation <= 0.
                omit_lower_bound(deviation, (c['deviation_positive'][t], 0.5),
                                 (c['deviation_negative'][t], 0.5))

            pv = v['pv'][t]
            availability = c['pv_available'][t]
            if pv.LB == 0.0 and availability.RHS == 0.0:
                # Substitute PV = 0 in the KKT system. Keep the primal column
                # and its fixing constraints for dispatch and meter accounting.
                fixed_zero.add(pv.index)
                omitted_rows.add(availability.index)

    stationarity = {index: gp.LinExpr() for index in variables if index not in fixed_zero}

    def add_gradient(expression, multiplier=1.0):
        expression = gp.LinExpr(expression)
        for j in range(expression.size()):
            index = expression.getVar(j).index
            if index in fixed_zero:
                continue
            if index not in stationarity:
                raise ValueError('Follower expression references a variable outside its block')
            stationarity[index] += expression.getCoeff(j) * multiplier

    local_cost = block.physical_cost + block.disutility_cost
    add_gradient(local_cost)
    dual_objective = gp.LinExpr(local_cost.getConstant())
    for t, exchange in block.net_exchange.items():
        add_gradient(exchange, prices[t])
        dual_objective += exchange.getConstant() * prices[t]

    def add_inequality(row, rhs, name):
        """Add the dual and complementarity for a normalized row <= rhs."""
        nonlocal dual_objective
        dual = model.addVar(lb=0, name=f'{name}_dual')
        slack = model.addVar(lb=0, name=f'{name}_slack')
        active = model.addVar(vtype=GRB.BINARY, name=f'{name}_active')
        model.addConstr(slack == rhs - row, name=f'{name}_slack_definition')
        model.addGenConstrIndicator(active, 1, slack == 0,
                                    name=f'{name}_binding')
        model.addGenConstrIndicator(active, 0, dual == 0,
                                    name=f'{name}_zero_dual')
        add_gradient(row, dual)
        dual_objective -= rhs * dual

    for constraint in leaves(block.constraints):
        if constraint.index in omitted_rows:
            continue
        row = model.getRow(constraint)
        rhs = float(constraint.RHS)
        name = f'{prefix}{constraint.ConstrName}'
        if constraint.Sense == GRB.EQUAL:
            dual = model.addVar(lb=-GRB.INFINITY, name=f'{name}_dual')
            add_gradient(row, dual)
            dual_objective -= rhs * dual
        elif constraint.Sense == GRB.LESS_EQUAL:
            add_inequality(row, rhs, name)
        elif constraint.Sense == GRB.GREATER_EQUAL:
            add_inequality(-row, -rhs, name)
        else:
            raise ValueError(f'Unsupported follower constraint sense: {constraint.Sense}')

    # Bounds assigned via addVars are not explicit rows in block.constraints.
    for var in variables.values():
        if var.index in fixed_zero:
            continue
        if var.index not in implied_lbs and var.LB > -GRB.INFINITY:
            add_inequality(-gp.LinExpr(var), -float(var.LB),
                           f'{prefix}{var.VarName}_lb')
        if var.UB < GRB.INFINITY:
            add_inequality(gp.LinExpr(var), float(var.UB),
                           f'{prefix}{var.VarName}_ub')
    for index, gradient in stationarity.items():
        model.addConstr(gradient == 0,
                        name=f'{prefix}{variables[index].VarName}_stationarity')
    return dual_objective


@dataclass
class ReferenceResult:
    """Primal solution and objective for one member in R or I; C uses diagnostic flows."""
    consumer_id: str
    objective_DKK: float
    load_kW: np.ndarray
    pv_kW: np.ndarray
    import_kW: np.ndarray
    export_kW: np.ndarray
    net_exchange_kW: np.ndarray
    deviation_kW: np.ndarray
    soc_kWh: np.ndarray | None
    charge_kW: np.ndarray | None
    discharge_kW: np.ndarray | None
    solver_feasibility_tolerance: float | None = None

@dataclass
class CommunityResult:
    """Community dispatch with C balance duals or optimized DP prices."""
    model_type: str
    objective_DKK: float
    member_results: dict[str, ReferenceResult]
    community_import_kW: np.ndarray
    community_export_kW: np.ndarray
    community_exceedance_kW: np.ndarray
    balance_duals: np.ndarray | None
    internal_prices: np.ndarray | None = None
    mip_gap: float | None = None
    solver_status: int | None = None
    budget_balance: bool = False
    individual_rationality: bool = False
    price_bound_extension: float = 0.0
    best_bound_DKK: float | None = None
    solver_feasibility_tolerance: float | None = None
    solver_integrality_tolerance: float | None = None
    runtime_seconds: float | None = None


# ==========================================================
# COMMON MODEL INTERFACE
# ==========================================================

def solve_community(
    community: CommunityData,
    *,
    model_type: Literal["R", "I", "C", "DP"] = "R",
    terminal_soc: str = "cyclic",
    verbose: bool = False,
    budget_balance: bool = False,
    individual_rationality: bool = False,
    reference_costs_DKK: dict[str, float] | None = None,
    price_bound_extension: float = 0.0,
):
    """
    Solve the selected community optimization configuration.

    R: Reference
    I: Individual contracts
    C: Centralized community contract
    DP: Optimistic dynamic pricing (consumer KKT MILP), optionally budget balanced
    """

    optimization = CommunityModel(
        community,
        model_type=model_type,
        terminal_soc=terminal_soc,
        verbose=verbose,
        budget_balance=budget_balance,
        individual_rationality=individual_rationality,
        reference_costs_DKK=reference_costs_DKK,
        price_bound_extension=price_bound_extension,
    )

    optimization.build()

    return optimization.solve()

def solve_individual_member(
    member: InputData,
    *,
    contract=None,
    individual_cap_kW=None,
    terminal_soc: str = "cyclic",
    verbose: bool = False,
) -> ReferenceResult:
    """
    Solve one consumer under Model R or Model I.

    Model R: contract=None
    Model I: contract provided, with individual capacity limit.
    """

    model = gp.Model(
        f'{"I" if contract is not None else "R"}_{member.consumer_id}'
    )
    model.Params.OutputFlag = int(verbose)

    block = add_consumer_constraints(
        model, member, terminal_soc=terminal_soc
    )

    T = range(member.n_hours)

    # Individual electricity meter
    imp = model.addVars(T, lb=0, name="grid_import")
    exp = model.addVars(T, lb=0, name="grid_export")

    model.addConstrs(
        (
            imp[t] - exp[t] == block.net_exchange[t]
            for t in T
        ),
        name="individual_meter_balance",
    )

    if member.max_import_kW is not None:
        model.addConstrs(
            (imp[t] <= member.max_import_kW for t in T),
            name="import_limit",
        )

    if member.max_export_kW is not None:
        model.addConstrs(
            (exp[t] <= member.max_export_kW for t in T),
            name="export_limit",
        )

    # --------------------------------------------------------
    # Grid tariffs: full tariffs in R, discounted tariffs in I
    # --------------------------------------------------------

    beta = (
        0.0
        if contract is None
        else float(contract.tariff_discount_ratio)
    )

    procurement = gp.quicksum(
        (
            float(member.energy_price[t])
            + (1 - beta) * member.import_tariff
        ) * imp[t]
        -
        (
            float(member.energy_price[t])
            - (1 - beta) * member.export_tariff
        ) * exp[t]
        for t in T
    )

    # --------------------------------------------------------
    # Congestion penalty: only applies to Model I
    # --------------------------------------------------------

    penalty = gp.LinExpr(0.0)

    if contract is not None:

        if individual_cap_kW is None:
            raise ValueError("Model I requires individual_cap_kW")

        cap = np.asarray(individual_cap_kW, dtype=float)

        if cap.shape != (member.n_hours,) or np.any(cap < 0):
            raise ValueError("Invalid individual capacity limit")

        excess = model.addVars(
            T, lb=0, name="individual_exceedance"
        )

        model.addConstrs(
            (
                excess[t] >= imp[t] - float(cap[t])
                for t in T
            ),
            name="individual_cap_exceedance",
        )

        penalty = (
            float(contract.penalty_DKK_per_kWh)
            * gp.quicksum(excess[t] for t in T)
        )

    # --------------------------------------------------------
    # Objective
    # --------------------------------------------------------

    model.setObjective(
        procurement
        + block.physical_cost
        + block.disutility_cost
        + penalty,
        GRB.MINIMIZE,
    )

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"Consumer {member.consumer_id}: "
            f"Gurobi status {model.Status}"
        )

    # --------------------------------------------------------
    # Extract results
    # --------------------------------------------------------

    v = block.variables

    def arr(x):
        return np.array([x[t].X for t in T], dtype=float)

    soc = (
        np.array(
            [v["soc"][t].X for t in range(member.n_hours + 1)]
        )
        if member.has_battery
        else None
    )

    return ReferenceResult(
        consumer_id=member.consumer_id,
        objective_DKK=model.ObjVal,
        load_kW=arr(v["load"]),
        pv_kW=arr(v["pv"]),
        import_kW=arr(imp),
        export_kW=arr(exp),
        net_exchange_kW=arr(imp) - arr(exp),
        deviation_kW=arr(v["deviation"]),
        soc_kWh=soc,
        charge_kW=arr(v["charge"]) if member.has_battery else None,
        discharge_kW=arr(v["discharge"]) if member.has_battery else None,
    )


def solve_reference_member(
    member: InputData,
    *,
    terminal_soc: str = "cyclic",
    verbose: bool = False,
) -> ReferenceResult:
    """Solve one consumer under Reference Model R."""

    return solve_individual_member(
        member,
        terminal_soc=terminal_soc,
        verbose=verbose,
    )

def solve_fixed_price_member(
    member: InputData,
    prices: np.ndarray,
    *,
    terminal_soc: str = "cyclic",
    verbose: bool = False,
) -> ReferenceResult:
    """Solve one consumer's optimal response to fixed internal electricity prices."""

    prices = np.asarray(prices, dtype=float)

    if prices.shape != (member.n_hours,):
        raise ValueError("Prices must match the hourly horizon")
    if not np.all(np.isfinite(prices)):
        raise ValueError("Prices must be finite")

    model = gp.Model(f"FixedPrice_{member.consumer_id}")
    model.Params.OutputFlag = int(verbose)

    block = add_consumer_constraints(
        model,
        member,
        terminal_soc=terminal_soc,
    )

    T = range(member.n_hours)

    if member.max_import_kW is not None:
        model.addConstrs(
            (block.net_exchange[t] <= member.max_import_kW for t in T),
            name="physical_import_limit",
        )

    if member.max_export_kW is not None:
        model.addConstrs(
            (block.net_exchange[t] >= -member.max_export_kW for t in T),
            name="physical_export_limit",
        )

    payment = gp.quicksum(
        float(prices[t]) * block.net_exchange[t]
        for t in T
    )

    model.setObjective(
        payment + block.physical_cost + block.disutility_cost,
        GRB.MINIMIZE,
    )

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"Fixed-price consumer {member.consumer_id}: "
            f"Gurobi status {model.Status}"
        )

    v = block.variables

    def arr(values):
        return np.array([values[t].X for t in T], dtype=float)

    net = np.array(
        [block.net_exchange[t].getValue() for t in T],
        dtype=float,
    )

    soc = (
        np.array([v["soc"][t].X for t in range(member.n_hours + 1)])
        if member.has_battery
        else None
    )

    return ReferenceResult(
        consumer_id=member.consumer_id,
        objective_DKK=float(model.ObjVal),
        load_kW=arr(v["load"]),
        pv_kW=arr(v["pv"]),
        import_kW=np.maximum(net, 0.0),
        export_kW=np.maximum(-net, 0.0),
        net_exchange_kW=net,
        deviation_kW=arr(v["deviation"]),
        soc_kWh=soc,
        charge_kW=arr(v["charge"]) if member.has_battery else None,
        discharge_kW=arr(v["discharge"]) if member.has_battery else None,
        solver_feasibility_tolerance=float(model.Params.FeasibilityTol),
    )


def _add_exact_community_meter(
    model: gp.Model,
    grid_import: gp.Var,
    grid_export: gp.Var,
    exceedance: gp.Var,
    capacity_limit: float,
    cap_exceeded: gp.Var,
    *,
    zero_exceedance_name: str,
    exact_exceedance_name: str,
    lower_bound_name: str | None = None,
) -> None:
    """Enforce one-hour net metering and actual cap excess.

    The pricing models build the exceedance lower bound earlier, with the
    contract. Fixed-price replay supplies its name to add it here.
    """
    model.addSOS(GRB.SOS_TYPE1, [grid_import, grid_export])
    excess = grid_import - float(capacity_limit)
    if lower_bound_name is not None:
        model.addConstr(exceedance >= excess, name=lower_bound_name)
    model.addGenConstrIndicator(
        cap_exceeded, 0, exceedance == 0, name=zero_exceedance_name
    )
    model.addGenConstrIndicator(
        cap_exceeded, 1, exceedance == excess, name=exact_exceedance_name
    )


def solve_fixed_price_community_response(
    community: CommunityData,
    prices: np.ndarray,
    minimum_objectives_DKK: dict[str, float],
    *,
    response_mode: Literal["optimistic", "pessimistic"] = "optimistic",
    optimal_face_tolerance_DKK: float = 1e-6,
    terminal_soc: str = "cyclic",
    verbose: bool = False,
) -> CommunityResult:
    """Optimize community cost over the members' fixed-price optimal faces."""
    if response_mode not in {"optimistic", "pessimistic"}:
        raise ValueError("response_mode must be 'optimistic' or 'pessimistic'")
    if not community.members:
        raise ValueError("Community must contain at least one member")
    member_ids = [member.consumer_id for member in community.members]
    if len(member_ids) != len(set(member_ids)):
        raise ValueError("Community consumer IDs must be unique")
    if set(minimum_objectives_DKK) != set(member_ids):
        raise ValueError("Minimum objectives must match all community members")
    if not np.isfinite(optimal_face_tolerance_DKK) or optimal_face_tolerance_DKK < 0:
        raise ValueError("Optimal-face tolerance must be finite and nonnegative")

    n = community.members[0].n_hours
    if any(member.n_hours != n for member in community.members):
        raise ValueError("All community members must have the same hourly horizon")
    prices = np.asarray(prices, dtype=float)
    if prices.shape != (n,) or not np.all(np.isfinite(prices)):
        raise ValueError(f"Prices must contain exactly {n} finite hourly values")
    objective_values = {
        cid: float(value) for cid, value in minimum_objectives_DKK.items()
    }
    if not np.all(np.isfinite(list(objective_values.values()))):
        raise ValueError("Minimum individual objectives must be finite")

    reference = community.members[0]
    for member in community.members[1:]:
        if (
            not np.allclose(member.energy_price, reference.energy_price, rtol=0, atol=1e-12)
            or not np.isclose(member.import_tariff, reference.import_tariff, rtol=0, atol=1e-12)
            or not np.isclose(member.export_tariff, reference.export_tariff, rtol=0, atol=1e-12)
        ):
            raise ValueError("Community meter requires common prices and tariffs")
    if not np.all(np.isfinite(reference.energy_price)):
        raise ValueError("Day-ahead prices must be finite")

    beta = float(community.contract.tariff_discount_ratio)
    penalty_rate = float(community.contract.penalty_DKK_per_kWh)
    capacity = np.asarray(community.contract.capacity_limit_kW, dtype=float)
    if not np.isfinite(beta) or not np.isfinite(penalty_rate):
        raise ValueError("Community tariff discount and penalty must be finite")
    if capacity.shape != (n,) or not np.all(np.isfinite(capacity)) or np.any(capacity < 0):
        raise ValueError("Community capacity limit must be finite, nonnegative, and hourly")

    model = gp.Model("FixedPriceCommunityResponse")
    model.Params.OutputFlag = int(verbose)
    model.Params.FeasibilityTol = 1e-8
    model.Params.IntFeasTol = 1e-8
    model.Params.OptimalityTol = 1e-8
    try:
        blocks = {
            member.consumer_id: add_consumer_constraints(
                model, member, terminal_soc=terminal_soc, explicit_load_bounds=False
            )
            for member in community.members
        }
        if response_mode == "pessimistic":
            for member in community.members:
                cid = member.consumer_id
                block = blocks[cid]
                if member.reference_load is None:
                    raise ValueError(f"{cid}: linear reference load required")
                load_difference = model.addVars(
                    n,
                    lb=-GRB.INFINITY,
                    name=f"{cid}_load_difference",
                )
                for t in range(n):
                    model.addConstr(
                        load_difference[t]
                        == block.variables["load"][t]
                        - float(member.reference_load[t]),
                        name=f"{cid}_load_difference_definition[{t}]",
                    )
                    model.addGenConstrAbs(
                        block.variables["deviation"][t],
                        load_difference[t],
                        name=f"{cid}_exact_load_deviation[{t}]",
                    )
        individual_objectives = {}
        for member in community.members:
            cid = member.consumer_id
            block = blocks[cid]
            for t in range(n):
                net = block.net_exchange[t]
                if member.max_import_kW is not None:
                    model.addConstr(
                        net <= member.max_import_kW,
                        name=f"{cid}_physical_import_limit[{t}]",
                    )
                if member.max_export_kW is not None:
                    model.addConstr(
                        net >= -member.max_export_kW,
                        name=f"{cid}_physical_export_limit[{t}]",
                    )
            individual_objectives[cid] = (
                gp.quicksum(prices[t] * block.net_exchange[t] for t in range(n))
                + block.physical_cost
                + block.disutility_cost
            )
            model.addConstr(
                individual_objectives[cid]
                <= objective_values[cid] + optimal_face_tolerance_DKK,
                name=f"{cid}_optimal_face",
            )

        community_import = model.addVars(n, lb=0, name="community_import")
        community_export = model.addVars(n, lb=0, name="community_export")
        exceedance = model.addVars(n, lb=0, name="community_exceedance")
        exceeded = model.addVars(n, vtype=GRB.BINARY, name="cap_exceeded")
        aggregate_net = {
            t: gp.quicksum(blocks[cid].net_exchange[t] for cid in member_ids)
            for t in range(n)
        }
        for t in range(n):
            model.addConstr(
                community_import[t] - community_export[t] == aggregate_net[t],
                name=f"community_meter_balance[{t}]",
            )
            _add_exact_community_meter(
                model, community_import[t], community_export[t], exceedance[t],
                capacity[t], exceeded[t],
                zero_exceedance_name=f"zero_exceedance[{t}]",
                exact_exceedance_name=f"exact_exceedance[{t}]",
                lower_bound_name=f"community_capacity_exceedance[{t}]",
            )

        procurement = gp.quicksum(
            (float(reference.energy_price[t]) + (1 - beta) * reference.import_tariff)
            * community_import[t]
            - (float(reference.energy_price[t]) - (1 - beta) * reference.export_tariff)
            * community_export[t]
            for t in range(n)
        )
        local_cost = gp.quicksum(
            block.physical_cost + block.disutility_cost
            for block in blocks.values()
        )
        congestion_penalty = penalty_rate * gp.quicksum(exceedance[t] for t in range(n))
        community_objective = procurement + local_cost + congestion_penalty
        objective_sense = (
            GRB.MINIMIZE if response_mode == "optimistic" else GRB.MAXIMIZE
        )
        model.setObjective(community_objective, objective_sense)
        model.optimize()
        _require_fixed_price_response_optimal(model, response_mode)

        member_results = {}
        for member in community.members:
            cid = member.consumer_id
            block = blocks[cid]
            variables = block.variables

            def hourly(variable):
                return np.array([variable[t].X for t in range(n)], dtype=float)

            net = np.array([block.net_exchange[t].getValue() for t in range(n)])
            member_results[cid] = ReferenceResult(
                consumer_id=cid,
                objective_DKK=float(individual_objectives[cid].getValue()),
                load_kW=hourly(variables["load"]),
                pv_kW=hourly(variables["pv"]),
                import_kW=np.maximum(net, 0.0),
                export_kW=np.maximum(-net, 0.0),
                net_exchange_kW=net,
                deviation_kW=hourly(variables["deviation"]),
                soc_kWh=(
                    np.array([variables["soc"][t].X for t in range(n + 1)])
                    if member.has_battery else None
                ),
                charge_kW=hourly(variables["charge"]) if member.has_battery else None,
                discharge_kW=hourly(variables["discharge"]) if member.has_battery else None,
                solver_feasibility_tolerance=float(model.Params.FeasibilityTol),
            )

        mip_gap = float(model.MIPGap)
        return CommunityResult(
            model_type=f"FixedPrice{response_mode.title()}",
            objective_DKK=float(model.ObjVal),
            member_results=member_results,
            community_import_kW=np.array([community_import[t].X for t in range(n)]),
            community_export_kW=np.array([community_export[t].X for t in range(n)]),
            community_exceedance_kW=np.array([exceedance[t].X for t in range(n)]),
            balance_duals=None,
            internal_prices=prices.copy(),
            solver_status=int(model.Status),
            solver_feasibility_tolerance=float(model.Params.FeasibilityTol),
            solver_integrality_tolerance=float(model.Params.IntFeasTol),
            mip_gap=mip_gap if np.isfinite(mip_gap) else None,
            best_bound_DKK=(
                float(model.ObjBound) if np.isfinite(model.ObjBound) else None
            ),
            runtime_seconds=float(model.Runtime),
        )
    finally:
        model.dispose()


def _require_fixed_price_response_optimal(model, response_mode: str) -> None:
    if model.Status == GRB.OPTIMAL:
        return
    status_names = {
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.TIME_LIMIT: "TIME_LIMIT",
    }
    status_name = status_names.get(model.Status, "NOT_OPTIMAL")
    incumbent_details = "no feasible incumbent"
    if model.SolCount > 0:
        bound = float(model.ObjBound)
        bound_text = f"{bound:.17g} DKK" if np.isfinite(bound) else "unavailable"
        mip_gap = float(model.MIPGap)
        mip_gap_text = f"{mip_gap:.17g}" if np.isfinite(mip_gap) else "unavailable"
        incumbent_details = (
            "feasible incumbent is not proven optimal; "
            f"incumbent objective={float(model.ObjVal):.17g} DKK; "
            f"best bound={bound_text}; "
            f"MIP gap={mip_gap_text}"
        )
    raise RuntimeError(
        f"Fixed-price {response_mode} community response did not reach "
        f"proven optimality ({status_name}, Gurobi status {model.Status}); "
        f"runtime={float(model.Runtime):.17g} seconds; {incumbent_details}; "
        "the individual optimal-face tolerance was not relaxed"
    )


def solve_reference(community: CommunityData, *, terminal_soc: str = 'cyclic',
                    verbose: bool = False) -> dict[str, ReferenceResult]:
    """Solve all members independently, as required by reference model R."""
    return {m.consumer_id: solve_reference_member(m, terminal_soc=terminal_soc,
                                                  verbose=verbose)
            for m in community.members}

def solve_individual_contracts(
    community: CommunityData,
    *,
    terminal_soc: str = "cyclic",
    verbose: bool = False,
) -> dict[str, ReferenceResult]:
    """
    Model I: Individual DSO contracts.

    Each consumer:
    - Optimizes independently
    - Receives discounted grid tariffs
    - Has an individual capacity limit
    - Pays penalties for exceeding that limit
    """

    contract = community.contract

    # Check that every consumer has an individual capacity limit
    if set(contract.individual_capacity_limit_kW) != set(
        community.member_ids
    ):
        raise ValueError(
            "Individual capacity limits do not match community members"
        )

    # Check that individual limits sum to the community limit
    total_individual_cap = np.sum(
        [
            contract.individual_capacity_limit_kW[cid]
            for cid in community.member_ids
        ],
        axis=0,
    )

    if not np.allclose(
        total_individual_cap,
        contract.capacity_limit_kW,
        atol=1e-4,
    ):
        raise ValueError(
            "Individual caps do not sum to the community cap"
        )

    # Solve each consumer independently
    return {
        member.consumer_id: solve_individual_member(
            member,
            contract=contract,
            individual_cap_kW=(
                contract.individual_capacity_limit_kW[
                    member.consumer_id
                ]
            ),
            terminal_soc=terminal_soc,
            verbose=verbose,
        )
        for member in community.members
    }



# ==========================================================
# PARAMETRIZED COMMUNITY MODEL (R / I / C / DP)
# ==========================================================

#That for Q2 and Q3 the same price bounds are used for each scenario
def dp_price_bounds(community, delta=0.0):
        member = community.members[0]
        beta = community.contract.tariff_discount_ratio
        alpha = community.contract.penalty_DKK_per_kWh
        T = range(member.n_hours)

        lower = {
            t: float(member.energy_price[t])
            - (1-beta)*member.export_tariff - delta
            for t in T
        }
        upper = {
            t: float(member.energy_price[t])
            + (1-beta)*member.import_tariff + alpha + delta
            for t in T
        }
        return lower, upper

class CommunityModel:
    """Shared physical LP for R/I/C; DP adds prices and follower KKT conditions."""

    def __init__(self, community: CommunityData, model_type: Literal['R', 'I', 'C', 'DP'] = 'R',
                 terminal_soc: str = 'cyclic', verbose: bool = False, *, budget_balance: bool = False,
                 individual_rationality: bool = False, reference_costs_DKK: dict[str, float] | None = None,
                 price_bound_extension: float = 0.0, reduce_kkt: bool = False):
        self.price_bound_extension = float(price_bound_extension)
        if not np.isfinite(self.price_bound_extension):
            raise ValueError('Price bound extension must be finite')
        if self.price_bound_extension < 0:
            raise ValueError('Price bound extension must be non-negative')
        if self.price_bound_extension != 0 and model_type != 'DP':
            raise ValueError('Price bound extension is only supported for Model DP')
        self.community = community
        self.config = get_model_configuration(community, model_type, budget_balance=budget_balance,
                                              individual_rationality=individual_rationality)
        self.reference_costs_DKK = reference_costs_DKK
        self.reduce_kkt = reduce_kkt
        self.terminal_soc = terminal_soc
        self.model = gp.Model(f'Community_{model_type}')
        self.model.Params.OutputFlag = int(verbose)
        if model_type == 'DP':
            self.model.Params.MIPGap = 1e-6
            self.model.Params.TimeLimit = 300.0
        n = community.members[0].n_hours
        if any(member.n_hours != n for member in community.members):
            raise ValueError('All members must have the same hourly horizon')
        self.T = range(n)
        self.blocks = {}
        self.member_import = {}
        self.member_export = {}
        self.community_import = None
        self.community_export = None
        self.exceedance = None
        self.balance_constraints = None
        self.internal_prices = None
        self.follower_dual_objectives = {}
        self.penalty_cost = gp.LinExpr(0.0)
        self.objective_components = {}

    def build(self):
        self._build_consumers()
        self._build_metering()
        self._build_contract()
        if self.config.model_type == 'DP':
            self._build_internal_prices()
            self._build_follower_optimality()
        self._build_objective()
        if self.config.model_type == 'DP' and self.config.budget_balance:
            self._enforce_exact_bb_accounting()
            self._build_budget_balance()
        if self.config.model_type == 'DP' and self.config.individual_rationality:
            self._build_individual_rationality()
        return self

    def _build_consumers(self):
        for member in self.community.members:
            self.blocks[member.consumer_id] = add_consumer_constraints(
                self.model, member, terminal_soc=self.terminal_soc
            )

    def _build_metering(self):
        m, T = self.model, self.T
        if self.config.metering == 'individual':
            for member in self.community.members:
                cid = member.consumer_id
                block = self.blocks[cid]
                imp = m.addVars(T, lb=0, name=f'{cid}_grid_import')
                exp = m.addVars(T, lb=0, name=f'{cid}_grid_export')
                self.member_import[cid] = imp
                self.member_export[cid] = exp
                m.addConstrs((imp[t] - exp[t] == block.net_exchange[t] for t in T),
                             name=f'{cid}_meter_balance')
                if member.max_import_kW is not None:
                    m.addConstrs((imp[t] <= member.max_import_kW for t in T),
                                 name=f'{cid}_import_limit')
                if member.max_export_kW is not None:
                    m.addConstrs((exp[t] <= member.max_export_kW for t in T),
                                 name=f'{cid}_export_limit')
        else:
            # One external meter, with individual physical connection limits retained.
            reference = self.community.members[0]
            for member in self.community.members[1:]:
                if (not np.allclose(member.energy_price, reference.energy_price)
                        or not np.isclose(member.import_tariff, reference.import_tariff)
                        or not np.isclose(member.export_tariff, reference.export_tariff)):
                    raise ValueError('Community meter requires common prices and tariffs')
            self.community_import = m.addVars(T, lb=0, name='community_import')
            self.community_export = m.addVars(T, lb=0, name='community_export')
            self.balance_constraints = m.addConstrs((
                self.community_import[t] - self.community_export[t]
                == gp.quicksum(self.blocks[cid].net_exchange[t]
                               for cid in self.community.member_ids)
                for t in T
            ), name='community_balance')
            for member in self.community.members:
                cid = member.consumer_id
                block = self.blocks[cid]
                net = block.net_exchange
                if member.max_import_kW is not None:
                    block.constraints['physical_import'] = m.addConstrs(
                        (net[t] <= member.max_import_kW for t in T),
                        name=f'{cid}_physical_import_limit')
                if member.max_export_kW is not None:
                    block.constraints['physical_export'] = m.addConstrs(
                        (net[t] >= -member.max_export_kW for t in T),
                        name=f'{cid}_physical_export_limit')

    def _build_contract(self):
        contract, T, m = self.community.contract, self.T, self.model
        kind = self.config.capacity_contract
        if kind == 'none':
            return
        alpha = float(contract.penalty_DKK_per_kWh)
        if kind == 'individual':
            if set(contract.individual_capacity_limit_kW) != set(self.community.member_ids):
                raise ValueError('Individual caps do not match community members')
            total_cap = np.sum([contract.individual_capacity_limit_kW[cid]
                                for cid in self.community.member_ids], axis=0)
            if not np.allclose(total_cap, contract.capacity_limit_kW, atol=1e-4):
                raise ValueError('Individual caps do not sum to community cap')
            self.exceedance = {}
            for cid in self.community.member_ids:
                cap = np.asarray(contract.individual_capacity_limit_kW[cid], dtype=float)
                if cap.shape != (len(T),) or np.any(cap < 0):
                    raise ValueError(f'Invalid cap for {cid}')
                excess = m.addVars(T, lb=0, name=f'{cid}_exceedance')
                self.exceedance[cid] = excess
                m.addConstrs((excess[t] >= self.member_import[cid][t] - float(cap[t])
                              for t in T), name=f'{cid}_capacity_exceedance')
                self.penalty_cost += alpha * gp.quicksum(excess[t] for t in T)
        else:
            cap = np.asarray(contract.capacity_limit_kW, dtype=float)
            if cap.shape != (len(T),) or np.any(cap < 0):
                raise ValueError('Invalid community capacity profile')
            self.exceedance = m.addVars(T, lb=0, name='community_exceedance')
            m.addConstrs((self.exceedance[t] >= self.community_import[t] - float(cap[t])
                          for t in T), name='community_capacity_exceedance')
            self.penalty_cost = alpha * gp.quicksum(self.exceedance[t] for t in T)

    def _build_internal_prices(self):
        lower, upper = dp_price_bounds(
            self.community, self.price_bound_extension
        )
        self.internal_prices = self.model.addVars(
            self.T, lb=lower, ub=upper, name="internal_price"
        )

    def _build_follower_optimality(self):
        """Require optimal consumer responses, with optimistic tie breaking."""
        for cid, block in self.blocks.items():
            self.follower_dual_objectives[cid] = add_consumer_kkt(
                self.model, block, self.internal_prices, prefix=f'kkt_{cid}_', reduce_kkt=self.reduce_kkt)

    def _build_objective(self):
        T, beta = self.T, self.config.tariff_discount
        physical = gp.quicksum(b.physical_cost for b in self.blocks.values())
        disutility = gp.quicksum(b.disutility_cost for b in self.blocks.values())
        procurement = gp.LinExpr(0.0)
        if self.config.metering == 'individual':
            for member in self.community.members:
                imp = self.member_import[member.consumer_id]
                exp = self.member_export[member.consumer_id]
                procurement += gp.quicksum(
                    (float(member.energy_price[t]) + (1-beta)*member.import_tariff)*imp[t]
                    - (float(member.energy_price[t]) - (1-beta)*member.export_tariff)*exp[t]
                    for t in T)
        else:
            member = self.community.members[0]
            procurement = gp.quicksum(
                (float(member.energy_price[t]) + (1-beta)*member.import_tariff)
                * self.community_import[t]
                - (float(member.energy_price[t]) - (1-beta)*member.export_tariff)
                * self.community_export[t]
                for t in T)
        self.objective_components = dict(procurement=procurement, physical=physical,
                                         disutility=disutility, penalty=self.penalty_cost)
        self.model.setObjective(procurement + physical + disutility + self.penalty_cost,
                                GRB.MINIMIZE)

    def _enforce_exact_bb_accounting(self):
        """For BB only, exclude simultaneous trade and inflated DSO penalties."""
        m = self.model
        active = m.addVars(self.T, vtype=GRB.BINARY, name='bb_cap_exceeded')
        cap = self.community.contract.capacity_limit_kW
        for t in self.T:
            _add_exact_community_meter(
                m, self.community_import[t], self.community_export[t], self.exceedance[t],
                cap[t], active[t],
                zero_exceedance_name=f'bb_zero_exceedance[{t}]',
                exact_exceedance_name=f'bb_exact_exceedance[{t}]',
            )

    def _build_budget_balance(self):
        """Enforce zero manager surplus using linear follower-duality payments."""
        payments = gp.quicksum(
            self.follower_dual_objectives[cid] - block.physical_cost - block.disutility_cost
            for cid, block in self.blocks.items())
        external = self.objective_components['procurement'] + self.objective_components['penalty']
        self.model.addConstr(payments == external, name='budget_balance')

    def _build_individual_rationality(self):
        """Bound each follower's optimal total cost by its Model I cost."""
        if self.reference_costs_DKK is None:
            raise ValueError('Individual Rationality requires Model I costs')
        if set(self.reference_costs_DKK) != set(self.blocks):
            raise ValueError('Reference costs must match all community members')
        for cid in self.blocks:
            reference_cost = float(self.reference_costs_DKK[cid])
            if not np.isfinite(reference_cost):
                raise ValueError(f'Invalid Model I cost for {cid}')
            self.model.addConstr(self.follower_dual_objectives[cid] <= reference_cost,
                                 name=f'individual_rationality_{cid}')

    def solve(self):
        self.model.optimize()
        if self.model.Status != GRB.OPTIMAL:
            if self.config.model_type != 'DP' or self.model.SolCount == 0:
                detail = '; no feasible incumbent available' if self.model.SolCount == 0 else ''
                status = {GRB.INFEASIBLE: 'INFEASIBLE', GRB.TIME_LIMIT: 'TIME_LIMIT',
                          GRB.INF_OR_UNBD: 'INF_OR_UNBD', GRB.UNBOUNDED: 'UNBOUNDED'}.get(
                              self.model.Status, 'solver stopped')
                variant = 'DP + BB' if self.config.budget_balance else self.config.model_type
                if self.config.individual_rationality:
                    variant += ' + IR'
                raise RuntimeError(
                    f'Model {variant}: {status} (Gurobi status {self.model.Status}){detail}')
            warnings.warn(
                f'Model DP: returning a feasible incumbent, not proven optimal; '
                f'Gurobi status {self.model.Status}, MIP gap {self.model.MIPGap:.6g}',
                RuntimeWarning, stacklevel=2)
        return self._extract_results()

    def _extract_results(self):
        T = self.T
        def arr(vars_):
            return np.array([vars_[t].X for t in T], dtype=float)

        prices = arr(self.internal_prices) if self.config.model_type == 'DP' else None
        results = {}
        beta = self.config.tariff_discount
        for member in self.community.members:
            cid = member.consumer_id
            block = self.blocks[cid]
            v = block.variables
            net = np.array([block.net_exchange[t].getValue() for t in T], dtype=float)
            if self.config.metering == 'individual':
                imp, exp = arr(self.member_import[cid]), arr(self.member_export[cid])
            else:
                # Diagnostic member flows only: these are NOT external DSO-meter flows.
                imp, exp = np.maximum(net, 0.0), np.maximum(-net, 0.0)
            soc = (np.array([v['soc'][t].X for t in range(member.n_hours+1)])
                   if member.has_battery else None)
            # In C, a member objective is not defined until the dual settlement.
            cost = float('nan')
            if self.config.metering == 'individual':
                procurement = sum(
                    (float(member.energy_price[t]) + (1-beta)*member.import_tariff)*imp[t]
                    - (float(member.energy_price[t]) - (1-beta)*member.export_tariff)*exp[t]
                    for t in T)
                physical = sum(member.pv_marginal_cost * v['pv'][t].X for t in T)
                disutility = sum(member.linear_disutility * v['deviation'][t].X for t in T)
                penalty = (float(self.community.contract.penalty_DKK_per_kWh)
                           * sum(self.exceedance[cid][t].X for t in T)
                           if self.config.model_type == 'I' else 0.0)
                cost = float(procurement + physical + disutility + penalty)
            elif self.config.model_type == 'DP':
                cost = float(np.dot(prices, net) + block.physical_cost.getValue()
                             + block.disutility_cost.getValue())
            results[cid] = ReferenceResult(
                consumer_id=cid, objective_DKK=cost, load_kW=arr(v['load']),
                pv_kW=arr(v['pv']), import_kW=imp, export_kW=exp,
                net_exchange_kW=net, deviation_kW=arr(v['deviation']), soc_kWh=soc,
                charge_kW=arr(v['charge']) if member.has_battery else None,
                discharge_kW=arr(v['discharge']) if member.has_battery else None)
        if self.config.model_type in {'C', 'DP'}:
            return CommunityResult(
                model_type=self.config.model_type, objective_DKK=float(self.model.ObjVal),
                member_results=results, community_import_kW=arr(self.community_import),
                community_export_kW=arr(self.community_export),
                community_exceedance_kW=arr(self.exceedance),
                balance_duals=(np.array([self.balance_constraints[t].Pi for t in T], dtype=float)
                               if self.config.model_type == 'C' else None),
                internal_prices=prices,
                mip_gap=float(self.model.MIPGap) if self.config.model_type == 'DP' else None,
                solver_status=int(self.model.Status), budget_balance=self.config.budget_balance,
                individual_rationality=self.config.individual_rationality,
                price_bound_extension=self.price_bound_extension,
                best_bound_DKK=(float(self.model.ObjBound)
                                if self.config.model_type == 'DP'
                                and np.isfinite(self.model.ObjBound) else None))
        total = sum(r.objective_DKK for r in results.values())
        if not np.isclose(total, self.model.ObjVal, atol=1e-5):
            raise RuntimeError(f'Member costs ({total}) differ from model objective ({self.model.ObjVal})')
        return results


# ==========================================================
# REFERENCE OPTIMAL-FACE DIAGNOSTIC
# ==========================================================

def follower_exchange_ranges(member, prices, *, objective_tolerance=1e-7,
                             quantity_tolerance=1e-4):
    """Range net exchange on one follower's epsilon-optimal face at fixed prices.

    A quantity threshold distinguishes substantive indifference from the small
    movements introduced by the objective tolerance. No community constraints
    enter these independent LPs. The result is specific to the posted prices.
    """
    prices = np.asarray(prices, dtype=float)
    if prices.shape != (member.n_hours,) or not np.all(np.isfinite(prices)):
        raise ValueError('Expected one finite price per hour')
    if not np.isfinite(objective_tolerance) or objective_tolerance <= 0:
        raise ValueError('Objective tolerance must be positive and finite')
    if not np.isfinite(quantity_tolerance) or quantity_tolerance <= 0:
        raise ValueError('Quantity tolerance must be positive and finite')
    import hashlib
    price_hash = hashlib.sha256(prices.astype('<f8').tobytes()).hexdigest()
    model = gp.Model('follower_optimal_face')
    model.Params.OutputFlag = 0
    try:
        block = add_consumer_constraints(model, member)
        for t, net in block.net_exchange.items():
            if member.max_import_kW is not None:
                model.addConstr(net <= member.max_import_kW)
            if member.max_export_kW is not None:
                model.addConstr(net >= -member.max_export_kW)
        bill = block.physical_cost + block.disutility_cost + gp.quicksum(
            prices[t] * net for t, net in block.net_exchange.items())
        model.setObjective(bill)
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError('Follower optimum was not certified')
        optimum = float(model.ObjVal)
        model.addConstr(bill <= optimum + objective_tolerance)
        rows = []
        for t, net in block.net_exchange.items():
            endpoints = []
            for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
                model.setObjective(net, sense)
                model.optimize()
                if model.Status != GRB.OPTIMAL:
                    raise RuntimeError('Follower exchange range was not certified')
                endpoints.append(float(model.ObjVal))
            rows.append(dict(consumer_id=member.consumer_id, hour=t+1,
                             minimum_net_import_kW=endpoints[0], maximum_net_import_kW=endpoints[1],
                             range_kW=max(0., endpoints[1]-endpoints[0]),
                             indifferent=bool(endpoints[1]-endpoints[0] > quantity_tolerance),
                             optimal_bill_DKK=optimum,
                             price_vector_sha256=price_hash,
                             objective_tolerance_DKK=objective_tolerance,
                             quantity_tolerance_kW=quantity_tolerance))
        return rows
    finally:
        model.dispose()

def reference_exceedance_range(community, *, tolerance=1e-7):
    """Find the min/max gross exceedance on R's optimal face, when linear there.

    A separate model is used. First fix its economic objective at its optimum.
    Bound the aggregate import in every hour with two LPs. If no hour can cross
    the cap, total exceedance is affine on this face and two further LPs give
    its exact range, up to solver tolerances. Otherwise return certified=False;
    no benchmark is passed without a certified interval. This does not pick a
    new reference schedule or tune the solution toward the supplied number.
    """
    opt = CommunityModel(community, "R").build()
    model = opt.model
    try:
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError("Reference diagnostic could not optimize R")
        primary = model.getObjective()
        optimum = float(model.ObjVal)
        model.addConstr(primary == optimum, name="fix_reference_economic_optimum")
        imports = [gp.quicksum(opt.member_import[cid][t] for cid in community.member_ids)
                   for t in opt.T]

        def solve(expression, sense):
            model.setObjective(expression, sense)
            model.optimize()
            if model.Status != GRB.OPTIMAL:
                raise RuntimeError("Reference optimal-face diagnostic failed")
            return float(model.ObjVal)

        ranges = [(solve(expression, GRB.MINIMIZE), solve(expression, GRB.MAXIMIZE))
                  for expression in imports]
        lower, upper = np.array(ranges).T
        cap = np.asarray(community.contract.capacity_limit_kW)
        above = lower >= cap - tolerance
        below = upper <= cap + tolerance
        ambiguous = ~(above | below)
        report = dict(certified=not bool(ambiguous.any()), optimal_cost_DKK=optimum,
                      solver_tolerance=tolerance,
                      hourly_min_import_kW=lower.tolist(), hourly_max_import_kW=upper.tolist(),
                      hours_crossing_cap=(np.flatnonzero(ambiguous) + 1).tolist())
        if ambiguous.any():
            report.update(minimum_exceedance_kWh=None, maximum_exceedance_kWh=None)
        else:
            expression = gp.quicksum(imports[t] - float(cap[t])
                                     for t in range(len(imports)) if above[t])
            minimum = solve(expression, GRB.MINIMIZE)
            maximum = solve(expression, GRB.MAXIMIZE)
            report.update(minimum_exceedance_kWh=max(0.0, minimum),
                          maximum_exceedance_kWh=max(0.0, maximum))
        return report
    finally:
        model.dispose()



def solve_ir_priorities(model, slacks, cost, time_limit):
    """Minimize shortfall, then cost under the best shortfall ceiling found."""
    names = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT",
             GRB.INFEASIBLE: "INFEASIBLE", GRB.INTERRUPTED: "INTERRUPTED"}

    def finite(value):
        return float(value) if np.isfinite(value) else None

    def record():
        return dict(status=names.get(model.Status, str(model.Status)), solver_status=int(model.Status),
                    solutions=int(model.SolCount), runtime_seconds=float(model.Runtime),
                    best_bound_DKK=finite(model.ObjBound),
                    incumbent_DKK=finite(model.ObjVal) if model.SolCount else None,
                    mip_gap=finite(model.MIPGap) if model.SolCount else None)

    total_slack = gp.quicksum(slacks.values())
    cost_gap = model.Params.MIPGap
    cost_absolute_gap = model.Params.MIPGapAbs
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 1e-6
    model.setObjective(total_slack, GRB.MINIMIZE)
    model.optimize()
    primary = record()
    certified = (primary["incumbent_DKK"] is not None
                 and primary["incumbent_DKK"] - max(0.0, primary["best_bound_DKK"] or 0.0) <= 1e-6)
    phases = dict(shortfall=primary, cost=None, minimum_shortfall_certified=bool(certified),
                  shortfall_ceiling_DKK=None)
    if not model.SolCount:
        return phases

    ceiling = max(0.0, primary["incumbent_DKK"]) + 1e-6
    variables = model.getVars()
    start = model.getAttr("X", variables)
    model.addConstr(total_slack <= ceiling, name="minimum_shortfall_ceiling")
    model.update()
    model.setAttr("Start", variables, start)
    model.setObjective(cost, GRB.MINIMIZE)
    model.Params.MIPGap = cost_gap
    model.Params.MIPGapAbs = cost_absolute_gap
    model.optimize()
    phases.update(cost=record(), shortfall_ceiling_DKK=ceiling)
    return phases


class StochasticPricingModel:
    """Risk-neutral and CVaR-averse two-stage dynamic pricing with optional joint daily chance constraints on community imports."""

    def __init__(self, community, scenarios, *, verbose=False, expected_budget_balance=False, expected_individual_rationality=False, reference_costs_DKK=None,
        risk_weight=0.0,
        cvar_alpha=0.95,
        chance_epsilon=None,
        time_limit=300,
        reduce_kkt=False,
        soft_ir=None,
    ):
        self.community = community
        self.scenarios = list(scenarios)
        self.reduce_kkt = reduce_kkt
        self.kkt_start_dual_transfers = {}

        # CVaR parameters
        self.risk_weight = float(risk_weight)
        self.cvar_alpha = float(cvar_alpha)
        self.chance_epsilon = (
            None if chance_epsilon is None
            else float(chance_epsilon)
        )

        if not np.isfinite(self.risk_weight) or self.risk_weight < 0:
            raise ValueError("risk_weight must be finite and non-negative")

        if not np.isfinite(self.cvar_alpha) or not 0 <= self.cvar_alpha < 1:
            raise ValueError("cvar_alpha must be between 0 (inclusive) and 1 (exclusive)")

        if self.chance_epsilon is not None:
            if (
                not np.isfinite(self.chance_epsilon)
                or not 0 <= self.chance_epsilon <= 1
            ):
                raise ValueError(
                    "chance_epsilon must be between 0 and 1"
                )

        self.time_limit = float(time_limit)
        if not np.isfinite(self.time_limit) or self.time_limit <= 0:
            raise ValueError("time_limit must be positive and finite")

        self.expected_budget_balance = expected_budget_balance
        self.expected_individual_rationality = expected_individual_rationality
        self.reference_costs_DKK = reference_costs_DKK
        self.soft_ir = soft_ir
        self.ir_slacks = None

        if soft_ir not in (None, "expected", "scenario"):
            raise ValueError("Soft IR must be expected or scenario-wise")
        if soft_ir and (expected_individual_rationality or not expected_budget_balance):
            raise ValueError("Soft IR requires expected budget balance and replaces hard IR")
        if (expected_individual_rationality or soft_ir) and reference_costs_DKK is None:
            raise ValueError("Individual rationality requires Model I costs")

        if not self.scenarios:
            raise ValueError("At least one scenario is required")

        if not np.isclose(
            sum(s["probability"] for s in self.scenarios), 1.0
        ):
            raise ValueError("Probabilities must sum to one")

        self.model = gp.Model("SDP_expected_cost")
        self.model.Params.OutputFlag = int(verbose)
        self.model.Params.TimeLimit = self.time_limit
        self.model.Params.MIPGap = 1e-3

        self.T = range(community.members[0].n_hours)

        self.blocks = {}
        self.follower_cost = {}
        self.scenario_cost = {}
        self.external_cost = {}
        self.payments = {}
        self.imports = {}
        self.exports = {}
        self.exceedance = {}
        self.chance_violation = None

    def _build_chance_constraints(self):
        if self.chance_epsilon is None:
            return

        scenario_ids = [scenario["id"] for scenario in self.scenarios]
        self.chance_violation = self.model.addVars(
            scenario_ids,
            vtype=GRB.BINARY,
            name="chance_violation"
        )

        cap = self.community.contract.capacity_limit_kW

        for scenario in self.scenarios:
            s = scenario["id"]

            for t in self.T:
                self.model.addGenConstrIndicator(
                    self.chance_violation[s], 0,
                    self.imports[s][t] <= float(cap[t]),
                    name=f"chance_cap_s{s}_t{t}"
                )

        self.model.addConstr(
            gp.quicksum(
                float(scenario["probability"])
                * self.chance_violation[scenario["id"]]
                for scenario in self.scenarios
            ) <= self.chance_epsilon,
            name="chance_probability"
        )

    def build(self):
        m, T, community = self.model, self.T, self.community

        # Stage 1: One shared price vector
        lower, upper = dp_price_bounds(community)
        self.prices = m.addVars(
            T, lb=lower, ub=upper, name="price"
        )

        beta = community.contract.tariff_discount_ratio
        alpha = community.contract.penalty_DKK_per_kWh
        cap = community.contract.capacity_limit_kW
        reference = community.members[0]

        # Stage 2: Scenario-dependent consumer responses
        for scenario in self.scenarios:
            s = scenario["id"]
            members = scenario["members"]

            if {a.consumer_id for a in members} != set(community.member_ids):
                raise ValueError(f"Scenario {s}: invalid members")

            # Consumer blocks and KKT conditions
            for member in members:
                cid = member.consumer_id

                block = add_consumer_constraints(
                    m, member, prefix=f"s{s}_"
                )
                self.blocks[s, cid] = block

                # Individual physical connection limits
                if member.max_import_kW is not None:
                    block.constraints["physical_import"] = m.addConstrs(
                        (block.net_exchange[t] <= member.max_import_kW
                         for t in T),
                        name=f"s{s}_{cid}_physical_import"
                    )

                if member.max_export_kW is not None:
                    block.constraints["physical_export"] = m.addConstrs(
                        (block.net_exchange[t] >= -member.max_export_kW
                         for t in T),
                        name=f"s{s}_{cid}_physical_export"
                    )

                self.follower_cost[s, cid] = add_consumer_kkt(
                    m, block, self.prices,
                    prefix=f"kkt_s{s}_{cid}_",
                    reduce_kkt=self.reduce_kkt,
                    start_dual_transfers=self.kkt_start_dual_transfers,
                )

            # Scenario-specific community meter
            imp = m.addVars(T, lb=0, name=f"import_s{s}")
            exp = m.addVars(T, lb=0, name=f"export_s{s}")
            exceed = m.addVars(T, lb=0, name=f"exceed_s{s}")

            self.imports[s] = imp
            self.exports[s] = exp
            self.exceedance[s] = exceed

            m.addConstrs(
                (imp[t] - exp[t] == gp.quicksum(
                    self.blocks[s, cid].net_exchange[t]
                    for cid in community.member_ids
                ) for t in T),
                name=f"balance_s{s}"
            )

            m.addConstrs(
                (exceed[t] >= imp[t] - float(cap[t])
                 for t in T),
                name=f"cap_s{s}"
            )

            # External electricity cost
            procurement = gp.quicksum(
                (float(reference.energy_price[t])
                 + (1-beta)*reference.import_tariff) * imp[t]
                - (float(reference.energy_price[t])
                   - (1-beta)*reference.export_tariff) * exp[t]
                for t in T
            )

            penalty = alpha * gp.quicksum(
                exceed[t] for t in T
            )

            # Consumer PV and disutility costs
            local = gp.quicksum(
                self.blocks[s, cid].physical_cost
                + self.blocks[s, cid].disutility_cost
                for cid in community.member_ids
            )

            self.external_cost[s] = procurement + penalty
            self.scenario_cost[s] = self.external_cost[s] + local

            # Linearized payments, reusable for expected BB
            self.payments[s] = gp.quicksum(
                self.follower_cost[s, cid]
                - self.blocks[s, cid].physical_cost
                - self.blocks[s, cid].disutility_cost
                for cid in community.member_ids
            )

        self._build_chance_constraints()

        # Expected budget balance
        if self.expected_budget_balance:

            # Ensure exact grid accounting in each scenario
            for scenario in self.scenarios:
                s = scenario["id"]

                active = m.addVars(
                    T, vtype=GRB.BINARY,
                    name=f"bb_cap_active_s{s}"
                )

                for t in T:
                    _add_exact_community_meter(
                        m, self.imports[s][t], self.exports[s][t], self.exceedance[s][t],
                        cap[t], active[t],
                        zero_exceedance_name=f"bb_no_exceed_s{s}_t{t}",
                        exact_exceedance_name=f"bb_exceed_s{s}_t{t}",
                    )

            # Expected manager surplus
            self.expected_manager_surplus = gp.quicksum(
                float(scenario["probability"]) * (
                    self.payments[scenario["id"]]
                    - self.external_cost[scenario["id"]]
                )
                for scenario in self.scenarios
            )

            m.addConstr(
                self.expected_manager_surplus == 0,
                name="expected_budget_balance"
            )


        if self.soft_ir:
            self.ir_slacks = m.addVars(community.member_ids, lb=0, name="ir_slack")
        if self.expected_individual_rationality or self.soft_ir:
            for cid in community.member_ids:
                margins = {
                    scenario["id"]: self.follower_cost[scenario["id"], cid]
                    - self.reference_costs_DKK[scenario["id"]][cid]
                    for scenario in self.scenarios
                }
                slack = self.ir_slacks[cid] if self.soft_ir else 0
                if self.soft_ir == "scenario":
                    for sid, margin in margins.items():
                        m.addConstr(margin <= slack, name=f"scenario_ir_{sid}_{cid}")
                else:
                    expected = gp.quicksum(s["probability"] * margins[s["id"]] for s in self.scenarios)
                    m.addConstr(expected <= slack, name=f"expected_ir_{cid}")


        # Minimize expected community costs
        self.expected_community_cost = gp.quicksum(
            float(s["probability"]) * self.scenario_cost[s["id"]]
            for s in self.scenarios
        )

        objective = self.expected_community_cost

        # CVaR risk-averse objective
        self.cvar_cost = None

        if self.risk_weight > 0:

            # VaR threshold
            self.cvar_eta = m.addVar(
                lb=-GRB.INFINITY,
                name="cvar_eta"
            )

            # Scenario-specific excess costs
            scenario_ids = [s["id"] for s in self.scenarios]

            self.cvar_excess = m.addVars(
                scenario_ids,
                lb=0.0,
                name="cvar_excess"
            )

            # Excess cost constraints
            for scenario in self.scenarios:
                s = scenario["id"]

                m.addConstr(
                    self.cvar_excess[s]
                    >= self.scenario_cost[s] - self.cvar_eta,
                    name=f"cvar_excess_constraint_s{s}"
                )

            # Conditional Value at Risk
            self.cvar_cost = (
                self.cvar_eta
                + (1.0 / (1.0 - self.cvar_alpha))
                * gp.quicksum(
                    float(s["probability"])
                    * self.cvar_excess[s["id"]]
                    for s in self.scenarios
                )
            )

            # Risk-adjusted community objective
            objective = (
                self.expected_community_cost
                + self.risk_weight * self.cvar_cost
            )

        m.setObjective(
            objective,
            GRB.MINIMIZE
        )
        self.cost_objective = objective

        return self


    def solve(self):
        phases = None
        if self.soft_ir:
            phases = solve_ir_priorities(self.model, self.ir_slacks, self.cost_objective, self.time_limit)
        else:
            self.model.optimize()

        solver_status = int(self.model.Status)
        runtime_seconds = (sum(p["runtime_seconds"] for p in (phases["shortfall"], phases["cost"]) if p)
                           if phases else float(self.model.Runtime))
        bound = float(self.model.ObjBound) if phases is None or phases["cost"] else None
        meta = dict(
            priority_results=phases, soft_ir_mode=self.soft_ir,
            best_bound_DKK=bound if bound is not None and np.isfinite(bound) else None,
        )

        if self.model.SolCount == 0:
            return {
                **meta,
                "has_solution": False,
                "prices": None,
                "expected_cost_DKK": None,
                "risk_adjusted_objective_DKK": None,
                "cvar_cost_DKK": None,
                "risk_weight": self.risk_weight,
                "cvar_alpha": self.cvar_alpha,
                "scenario_costs_DKK": None,
                "expected_manager_surplus_DKK": None,
                "solver_status": solver_status,
                "mip_gap": None,
                "runtime_seconds": runtime_seconds,
                "time_limit_seconds": self.time_limit,
                "chance_epsilon": self.chance_epsilon,
                "chance_violation_indicators": None,
                "chance_allowed_probability": None,
                "chance_actual_violation_probability": None,
                "chance_constraint_satisfied": None,
            }

        chance_violation_indicators = None
        chance_allowed_probability = None
        chance_actual_violation_probability = None
        chance_constraint_satisfied = None

        if self.chance_epsilon is not None:
            chance_violation_indicators = {
                scenario["id"]: int(
                    round(float(self.chance_violation[scenario["id"]].X))
                )
                for scenario in self.scenarios
            }
            chance_allowed_probability = sum(
                float(scenario["probability"])
                * chance_violation_indicators[scenario["id"]]
                for scenario in self.scenarios
            )

            capacity = self.community.contract.capacity_limit_kW
            feasibility_tolerance = 1e-6
            chance_actual_violation_probability = sum(
                float(scenario["probability"])
                for scenario in self.scenarios
                if any(
                    float(self.imports[scenario["id"]][t].X)
                    > float(capacity[t]) + feasibility_tolerance
                    for t in self.T
                )
            )
            chance_constraint_satisfied = (
                chance_actual_violation_probability
                <= self.chance_epsilon + feasibility_tolerance
            )

        return {
            **meta,
            "ir_slacks_DKK": (
                {cid: float(self.ir_slacks[cid].X) for cid in self.community.member_ids}
                if self.soft_ir else None
            ),
            "has_solution": True,
            "prices": np.array(
                [self.prices[t].X for t in self.T]
            ),

            "expected_cost_DKK": float(
                self.expected_community_cost.getValue()
            ),

            "risk_adjusted_objective_DKK": float(
                self.model.ObjVal
            ),

            "cvar_cost_DKK": (
                float(self.cvar_cost.getValue())
                if self.cvar_cost is not None
                else None
            ),

            "risk_weight": self.risk_weight,
            "cvar_alpha": self.cvar_alpha,

            "scenario_costs_DKK": {
                s: expr.getValue()
                for s, expr in self.scenario_cost.items()
            },

            # Expected manager surplus
            "expected_manager_surplus_DKK": (
                float(self.expected_manager_surplus.getValue())
                if self.expected_budget_balance
                else None
            ),

            "solver_status": int(self.model.Status),
            "mip_gap": float(self.model.MIPGap),
            "runtime_seconds": runtime_seconds,
            "time_limit_seconds": self.time_limit,
            "chance_epsilon": self.chance_epsilon,
            "chance_violation_indicators": chance_violation_indicators,
            "chance_allowed_probability": chance_allowed_probability,
            "chance_actual_violation_probability": chance_actual_violation_probability,
            "chance_constraint_satisfied": chance_constraint_satisfied,
        }


