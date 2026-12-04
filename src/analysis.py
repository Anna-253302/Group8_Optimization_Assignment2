"""Post-processing and validation for Assignment 2.

Reference R and individual-contract I have *individual meters*: gross feeder
import is the SUM of individual imports, not the positive part of net trade.
The community contract C has a *single meter* and must be analysed separately.

Power is in kW, with hourly intervals (dt=1 h); energy is in kWh.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np
from gurobipy import GRB

from .data_loader import CommunityData, InputData
from .model import (
    ReferenceResult,
    CommunityResult,
    solve_fixed_price_member,
    solve_fixed_price_community_response,
)


@dataclass
class ReferenceMetrics:
    """Aggregated technical/economic results for the independent R models."""

    hours: np.ndarray
    gross_import_kW: np.ndarray
    gross_export_kW: np.ndarray
    net_exchange_kW: np.ndarray
    capacity_limit_kW: np.ndarray
    exceedance_kW: np.ndarray
    daily_import_kWh: float
    daily_export_kWh: float
    daily_net_import_kWh: float
    peak_import_kW: float
    exceedance_kWh: float
    congested_hours: int
    total_objective_DKK: float
    member_objectives_DKK: dict[str, float]


def analyse_reference(
    community: CommunityData,
    results: Mapping[str, ReferenceResult],
    *,
    dt_hours: float = 1.0,
    tolerance: float = 1e-7,
) -> ReferenceMetrics:
    """Aggregate Model R schedules and evaluate the *hypothetical* DSO cap.

    The cap and exceedance do NOT enter the optimization of R; they are used
    only to quantify the congestion R would create relative to the contract cap.
    """
    if dt_hours <= 0:
        raise ValueError('dt_hours must be positive')
    if not community.members:
        raise ValueError('community has no members')

    ids = [member.consumer_id for member in community.members]
    if set(ids) != set(results):
        raise ValueError(
            f'Result IDs do not match community: missing={set(ids)-set(results)}, '
            f'extra={set(results)-set(ids)}'
        )

    n = community.members[0].n_hours
    cap = np.asarray(community.contract.capacity_limit_kW, dtype=float)
    if cap.shape != (n,):
        raise ValueError(f'Capacity limit must have {n} hourly values, got {cap.shape}')

    imports = []
    exports = []
    for cid in ids:
        imp = np.asarray(results[cid].import_kW, dtype=float)
        exp = np.asarray(results[cid].export_kW, dtype=float)
        if imp.shape != (n,) or exp.shape != (n,):
            raise ValueError(f'{cid}: import/export arrays must have {n} values')
        if np.any(imp < -tolerance) or np.any(exp < -tolerance):
            raise ValueError(f'{cid}: negative import/export encountered')
        imports.append(np.maximum(imp, 0.0))
        exports.append(np.maximum(exp, 0.0))

    gross_import = np.sum(imports, axis=0)
    gross_export = np.sum(exports, axis=0)
    net_exchange = gross_import - gross_export
    exceedance = np.maximum(gross_import - cap, 0.0)

    physical_feeder_import = np.maximum(net_exchange, 0.0)

    physical_feeder_peak = float(
        np.max(physical_feeder_import)
    )

    physical_feeder_exceedance = float(
        np.sum(
            np.maximum(
                physical_feeder_import - cap,
                0.0,
            )
        ) * dt_hours
    )

    objectives = {cid: float(results[cid].objective_DKK) for cid in ids}
    return ReferenceMetrics(
        hours=np.arange(1, n + 1),
        gross_import_kW=gross_import,
        gross_export_kW=gross_export,
        net_exchange_kW=net_exchange,
        capacity_limit_kW=cap.copy(),
        exceedance_kW=exceedance,
        daily_import_kWh=float(gross_import.sum() * dt_hours),
        daily_export_kWh=float(gross_export.sum() * dt_hours),
        daily_net_import_kWh=float(net_exchange.sum() * dt_hours),
        peak_import_kW=float(gross_import.max()),
        exceedance_kWh=float(exceedance.sum() * dt_hours),
        congested_hours=int(np.count_nonzero(exceedance > tolerance)),
        total_objective_DKK=float(sum(objectives.values())),
        member_objectives_DKK=objectives,
    )


def validate_reference(
    community: CommunityData,
    metrics: ReferenceMetrics,
    *,
    atol: float = 0.11,
    print_table: bool = True,
    exceedance_range: dict | None = None,
) -> dict[str, bool]:
    """Compare R with supplied reference_model_R values for the selected day.

    Reference numbers are rounded (typically one decimal place); default
    tolerance 0.11 permits this rounding but still flags material differences.
    An optional certified optimal-face diagnostic can establish that differing
    exceedances are both optimal. Its optimum must match this result and the
    primary benchmark checks must pass. No tolerance is widened.
    Returns a dictionary of pass/fail checks; does not silently assert success.
    """
    expected = community.contract.reference_model_R
    fields = {
        'daily_import_kWh': metrics.daily_import_kWh,
        'peak_import_kW': metrics.peak_import_kW,
        'cost_DKK': metrics.total_objective_DKK,
        'exceedance_kWh': metrics.exceedance_kWh,
    }
    checks: dict[str, bool] = {}
    primary_pass = all(abs(fields[key] - float(expected[key])) <= atol
                       for key in fields if key != 'exceedance_kWh' and key in expected)
    if print_table:
        print(f"{'Metric':<24} {'Calculated':>12} {'Reference':>12} {'Difference':>12} {'Check':>8}")
        print('-' * 73)
    for key, actual in fields.items():
        if key not in expected:
            if print_table:
                print(f'{key:<24} {actual:>12.3f} {"N/A":>12} {"N/A":>12} {"SKIP":>8}')
            continue
        target = float(expected[key])
        diff = actual - target
        passed = abs(diff) <= atol
        status = "PASS" if passed else "FAIL"
        if (key == 'exceedance_kWh' and not passed and primary_pass
                and exceedance_range is not None and exceedance_range.get('certified')
                and np.isclose(metrics.total_objective_DKK,
                               exceedance_range['optimal_cost_DKK'], atol=1e-5, rtol=0)):
            lower = exceedance_range['minimum_exceedance_kWh']
            upper = exceedance_range['maximum_exceedance_kWh']
            if lower - 1e-5 <= actual <= upper + 1e-5 and lower - 1e-5 <= target <= upper + 1e-5:
                passed = True
                status = "ALT OPT"
        checks[key] = passed
        if print_table:
            print(f'{key:<24} {actual:>12.3f} {target:>12.3f} {diff:>+12.3f} {status:>8}')
    if print_table:
        if exceedance_range is not None and exceedance_range.get('certified'):
            print('Certified optimal R exceedance range: '
                  f"{exceedance_range['minimum_exceedance_kWh']:.6f} to "
                  f"{exceedance_range['maximum_exceedance_kWh']:.6f} kWh")
            print('ALT OPT means both exceedances belong to the optimal economic solution set.')
        print(f'Congested hours: {metrics.congested_hours}')
        print(f'Daily gross export: {metrics.daily_export_kWh:.2f} kWh')
    return checks

@dataclass
class IndividualContractMetrics:
    """Technical and economic results for Model I."""

    # Aggregated feeder results
    feeder: ReferenceMetrics

    # Individual contract exceedance
    individual_exceedance_kWh: float
    individual_penalty_DKK: float

    # Economic breakdown
    energy_market_DKK: float
    grid_tariffs_DKK: float
    pv_generation_DKK: float
    disutility_DKK: float

    # Results for each consumer
    member_cost_breakdown_DKK: dict[str, dict[str, float]]

@dataclass
class CommunityContractMetrics:
    """Technical and economic metrics for centralized Model C."""

    # Community meter
    community_import_kW: np.ndarray
    community_export_kW: np.ndarray
    community_net_exchange_kW: np.ndarray

    # Congestion
    capacity_limit_kW: np.ndarray
    exceedance_kW: np.ndarray
    peak_import_kW: float
    exceedance_kWh: float
    congested_hours: int

    # Daily energy
    daily_import_kWh: float
    daily_export_kWh: float
    daily_net_import_kWh: float

    # Economic results
    total_objective_DKK: float
    energy_market_DKK: float
    grid_tariffs_DKK: float
    pv_generation_DKK: float
    disutility_DKK: float
    community_penalty_DKK: float

    # Dual variables
    balance_duals: np.ndarray

def analyse_individual_contracts(
    community: CommunityData,
    results: Mapping[str, ReferenceResult],
    *,
    dt_hours: float = 1.0,
) -> IndividualContractMetrics:
    """
    Analyse Model I: Individual DSO contracts.

    Calculates:
    - Feeder congestion
    - Individual contract exceedance
    - Individual congestion penalties
    - Electricity market costs
    - Discounted grid tariffs
    - PV generation costs
    - Load disutility
    """

    # --------------------------------------------------
    # 1. Calculate aggregated feeder metrics
    # --------------------------------------------------

    feeder = analyse_reference(
        community,
        results,
        dt_hours=dt_hours,
    )

    contract = community.contract

    beta = float(contract.tariff_discount_ratio)
    alpha = float(contract.penalty_DKK_per_kWh)

    breakdown = {}

    # --------------------------------------------------
    # 2. Calculate costs for every consumer
    # --------------------------------------------------

    for member in community.members:

        cid = member.consumer_id
        r = results[cid]

        imp = np.asarray(r.import_kW, dtype=float)
        exp = np.asarray(r.export_kW, dtype=float)

        price = np.asarray(member.energy_price, dtype=float)

        # Individual DSO capacity limit
        cap = np.asarray(
            contract.individual_capacity_limit_kW[cid],
            dtype=float,
        )

        # --------------------------------------------------
        # Individual exceedance
        # --------------------------------------------------

        excess = np.maximum(imp - cap, 0.0)

        excess_kWh = float(
            np.sum(excess) * dt_hours
        )

        # --------------------------------------------------
        # Electricity market cost
        # --------------------------------------------------

        energy_market = float(
            np.sum(price * (imp - exp)) * dt_hours
        )

        # --------------------------------------------------
        # Discounted grid tariffs
        # --------------------------------------------------

        grid_tariffs = float(
            (1 - beta)
            * np.sum(
                member.import_tariff * imp
                + member.export_tariff * exp
            )
            * dt_hours
        )

        # --------------------------------------------------
        # PV generation costs
        # --------------------------------------------------

        pv_generation = float(
            member.pv_marginal_cost
            * np.sum(r.pv_kW)
            * dt_hours
        )

        # --------------------------------------------------
        # Load disutility
        # --------------------------------------------------

        disutility = float(
            member.linear_disutility
            * np.sum(r.deviation_kW)
            * dt_hours
        )

        # --------------------------------------------------
        # Individual congestion penalty
        # --------------------------------------------------

        penalty = alpha * excess_kWh

        # --------------------------------------------------
        # Store individual results
        # --------------------------------------------------

        breakdown[cid] = {
            "energy_market": energy_market,
            "grid_tariffs": grid_tariffs,
            "pv_generation": pv_generation,
            "disutility": disutility,
            "penalty": penalty,
            "individual_exceedance_kWh": excess_kWh,
        }

        # Check that our cost breakdown matches Gurobi
        calculated_objective = (
            energy_market
            + grid_tariffs
            + pv_generation
            + disutility
            + penalty
        )

        if not np.isclose(
            calculated_objective,
            r.objective_DKK,
            atol=1e-4,
        ):
            raise ValueError(
                f"Cost breakdown does not match "
                f"objective for {cid}: "
                f"{calculated_objective:.4f} vs "
                f"{r.objective_DKK:.4f}"
            )

    # --------------------------------------------------
    # 3. Aggregate costs across all consumers
    # --------------------------------------------------

    def total(key):
        return sum(
            values[key]
            for values in breakdown.values()
        )

    return IndividualContractMetrics(
        feeder=feeder,
        individual_exceedance_kWh=total(
            "individual_exceedance_kWh"
        ),
        individual_penalty_DKK=total("penalty"),
        energy_market_DKK=total("energy_market"),
        grid_tariffs_DKK=total("grid_tariffs"),
        pv_generation_DKK=total("pv_generation"),
        disutility_DKK=total("disutility"),
        member_cost_breakdown_DKK=breakdown,
    )

def print_three_model_comparison(
    r: ReferenceMetrics,
    i: IndividualContractMetrics,
    c: CommunityContractMetrics,
):
    """
    Compare the economic and technical performance
    of Models R, I and C.
    """

    # --------------------------------------------------
    # Model comparison
    # --------------------------------------------------

    rows = [
        (
            "Total objective [DKK]",
            r.total_objective_DKK,
            i.feeder.total_objective_DKK,
            c.total_objective_DKK,
        ),
        (
            "Daily import [kWh]",
            r.daily_import_kWh,
            i.feeder.daily_import_kWh,
            c.daily_import_kWh,
        ),
        (
            "Daily export [kWh]",
            r.daily_export_kWh,
            i.feeder.daily_export_kWh,
            c.daily_export_kWh,
        ),
        (
            "Peak import [kW]",
            r.peak_import_kW,
            i.feeder.peak_import_kW,
            c.peak_import_kW,
        ),
        (
            "Capacity exceedance [kWh]",
            r.exceedance_kWh,
            i.feeder.exceedance_kWh,
            c.exceedance_kWh,
        ),
        (
            "Congested hours",
            r.congested_hours,
            i.feeder.congested_hours,
            c.congested_hours,
        ),
    ]

    print("\n" + "=" * 75)
    print("MODEL COMPARISON: R vs I vs C")
    print("=" * 75)

    print(
        f"{'Metric':<35}"
        f"{'Model R':>13}"
        f"{'Model I':>13}"
        f"{'Model C':>13}"
    )

    print("-" * 75)

    for label, value_r, value_i, value_c in rows:
        print(
            f"{label:<35}"
            f"{value_r:>13.2f}"
            f"{value_i:>13.2f}"
            f"{value_c:>13.2f}"
        )

    # --------------------------------------------------
    # Economic savings from centralized coordination
    # --------------------------------------------------

    savings_R = r.total_objective_DKK - c.total_objective_DKK
    savings_I = i.feeder.total_objective_DKK - c.total_objective_DKK

    savings_R_pct = (
        savings_R / r.total_objective_DKK * 100
    )

    savings_I_pct = (
        savings_I / i.feeder.total_objective_DKK * 100
    )

    print("\nCENTRALIZED COMMUNITY SAVINGS")

    print(
        f"Compared with Model R: "
        f"{savings_R:.2f} DKK ({savings_R_pct:.1f}%)"
    )

    print(
        f"Compared with Model I: "
        f"{savings_I:.2f} DKK ({savings_I_pct:.1f}%)"
    )

    # --------------------------------------------------
    # Economic breakdown: Model I
    # --------------------------------------------------

    print("\nMODEL I - ECONOMIC BREAKDOWN")

    costs_I = [
        ("Energy market", i.energy_market_DKK),
        ("Grid tariffs", i.grid_tariffs_DKK),
        ("PV generation", i.pv_generation_DKK),
        ("Disutility", i.disutility_DKK),
        ("Individual penalties", i.individual_penalty_DKK),
    ]

    for label, value in costs_I:
        print(f"{label:<30} {value:>12.2f} DKK")

    print("-" * 48)
    print(
        f"{'Total objective':<30}"
        f"{i.feeder.total_objective_DKK:>12.2f} DKK"
    )

    # --------------------------------------------------
    # Economic breakdown: Model C
    # --------------------------------------------------

    print("\nMODEL C - ECONOMIC BREAKDOWN")

    costs_C = [
        ("Energy market", c.energy_market_DKK),
        ("Grid tariffs", c.grid_tariffs_DKK),
        ("PV generation", c.pv_generation_DKK),
        ("Disutility", c.disutility_DKK),
        ("Community penalties", c.community_penalty_DKK),
    ]

    for label, value in costs_C:
        print(f"{label:<30} {value:>12.2f} DKK")

    print("-" * 48)
    print(
        f"{'Total objective':<30}"
        f"{c.total_objective_DKK:>12.2f} DKK"
    )
    
def analyse_centralized_contract(
    community: CommunityData,
    results: CommunityResult,
    *,
    dt_hours: float = 1.0,
    tolerance: float = 1e-7,
) -> CommunityContractMetrics:
    """Analyse the centralized community contract (Model C)."""

    contract = community.contract

    beta = float(contract.tariff_discount_ratio)
    alpha = float(contract.penalty_DKK_per_kWh)

    imp = np.asarray(results.community_import_kW, dtype=float)
    exp = np.asarray(results.community_export_kW, dtype=float)

    cap = np.asarray(contract.capacity_limit_kW, dtype=float)

    net = imp - exp
    excess = np.maximum(imp - cap, 0.0)

    # Community market prices and tariffs
    member = community.members[0]

    price = np.asarray(member.energy_price, dtype=float)

    energy_market = float(
        np.sum(price * net) * dt_hours
    )

    grid_tariffs = float(
        (1 - beta)
        * np.sum(
            member.import_tariff * imp
            + member.export_tariff * exp
        )
        * dt_hours
    )

    pv_generation = float(
        sum(
            m.pv_marginal_cost
            * np.sum(results.member_results[m.consumer_id].pv_kW)
            * dt_hours
            for m in community.members
        )
    )

    disutility = float(
        sum(
            m.linear_disutility
            * np.sum(results.member_results[m.consumer_id].deviation_kW)
            * dt_hours
            for m in community.members
        )
    )

    penalty = float(
        alpha * np.sum(excess) * dt_hours
    )

    calculated_objective = (
        energy_market
        + grid_tariffs
        + pv_generation
        + disutility
        + penalty
    )

    if not np.isclose(
        calculated_objective,
        results.objective_DKK,
        atol=1e-4,
    ):
        raise ValueError(
            f"Model C cost breakdown mismatch: "
            f"{calculated_objective:.4f} vs "
            f"{results.objective_DKK:.4f}"
        )

    return CommunityContractMetrics(
        community_import_kW=imp,
        community_export_kW=exp,
        community_net_exchange_kW=net,
        capacity_limit_kW=cap,
        exceedance_kW=excess,
        peak_import_kW=float(np.max(imp)),
        exceedance_kWh=float(np.sum(excess) * dt_hours),
        congested_hours=int(np.count_nonzero(excess > tolerance)),
        daily_import_kWh=float(np.sum(imp) * dt_hours),
        daily_export_kWh=float(np.sum(exp) * dt_hours),
        daily_net_import_kWh=float(np.sum(net) * dt_hours),
        total_objective_DKK=float(results.objective_DKK),
        energy_market_DKK=energy_market,
        grid_tariffs_DKK=grid_tariffs,
        pv_generation_DKK=pv_generation,
        disutility_DKK=disutility,
        community_penalty_DKK=penalty,
        balance_duals=np.asarray(results.balance_duals),
    )


# ==========================================================
# DUAL SETTLEMENT AND MEMBER PARTICIPATION
# ==========================================================

@dataclass
class SettlementResult:
    """Daily DKK totals, member records and hourly prices in DKK/kWh."""

    members: list[dict]
    hourly: list[dict]
    costs: dict[str, dict[str, float]]
    summary: dict


def analyse_settlement(
    community: CommunityData,
    reference: Mapping[str, ReferenceResult],
    individual: Mapping[str, ReferenceResult],
    centralized: CommunityResult,
    *,
    tolerance: float = 1e-5,
) -> SettlementResult:
    """Settle C using its balance duals and compare every member with R and I.

    The existing model has one-hour intervals. Its balance is
    ``P_imp - P_exp == sum(q_i)``: Gurobi's RHS marginal (Pi) is the
    positive internal purchase price, without a sign flip. Check this using
    marginal external prices, including hours at and above the soft cap.
    Inputs are not mutated; C's diagnostic member objectives remain undefined.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    ids = community.member_ids
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Community must have unique, nonempty member IDs")
    if centralized.model_type != "C":
        raise ValueError("Settlement requires centralized Model C")
    for label, results in (("R", reference), ("I", individual),
                           ("C", centralized.member_results)):
        if set(results) != set(ids):
            raise ValueError(f"{label}: result IDs do not match community members")
        if any(results[cid].consumer_id != cid for cid in ids):
            raise ValueError(f"{label}: result consumer_id does not match its key")
    n = community.members[0].n_hours
    if any(m.n_hours != n for m in community.members):
        raise ValueError("All members must have the same horizon")

    def array(value, label):
        a = np.asarray(value, dtype=float)
        if a.shape != (n,) or not np.all(np.isfinite(a)):
            raise ValueError(f"{label}: expected {n} finite hourly values")
        return a

    def check(actual, expected, label):
        if not np.allclose(actual, expected, atol=tolerance, rtol=0):
            raise ValueError(f"Settlement validation failed: {label}")

    beta = float(community.contract.tariff_discount_ratio)
    alpha = float(community.contract.penalty_DKK_per_kWh)
    price = array(community.energy_price, "energy price")
    internal = array(centralized.balance_duals, "balance duals")
    imp = array(centralized.community_import_kW, "community import")
    exp = array(centralized.community_export_kW, "community export")
    cap = array(community.contract.capacity_limit_kW, "community cap")
    if np.any(imp < -tolerance) or np.any(exp < -tolerance):
        raise ValueError("Community import and export must be nonnegative")
    excess = np.maximum(imp - cap, 0.0)
    check(array(centralized.community_exceedance_kW, "exceedance"), excess,
          "community exceedance")
    buy = price + (1 - beta) * community.import_tariff
    sell = price - (1 - beta) * community.export_tariff
    # At the cap the subgradient is an interval, not a single marginal price.
    if np.any(internal < sell - tolerance) or np.any(internal > buy + alpha + tolerance):
        raise ValueError("Internal prices violate external price bounds; check dual sign")
    slack_import = (imp > tolerance) & (imp < cap - tolerance)
    above_cap = imp > cap + tolerance
    at_cap = (imp > tolerance) & (np.abs(imp - cap) <= tolerance)
    check(internal[slack_import], buy[slack_import], "slack-import price / dual sign")
    check(internal[above_cap], (buy + alpha)[above_cap], "above-cap price")
    check(internal[exp > tolerance], sell[exp > tolerance], "export price")
    if np.any(internal[at_cap] < buy[at_cap] - tolerance):
        raise ValueError("Internal price below import price at the binding cap")
    idle = (imp <= tolerance) & (exp <= tolerance) & (cap > tolerance)
    if np.any(internal[idle] > buy[idle] + tolerance):
        raise ValueError("Internal price above import price at an idle, slack meter")

    energy = price * (imp - exp)
    tariffs = (1 - beta) * (community.import_tariff * imp + community.export_tariff * exp)
    penalty = alpha * excess
    external = energy + tariffs + penalty
    components = ("energy_market_DKK", "grid_tariffs_DKK", "penalty_DKK",
                  "pv_generation_DKK", "disutility_DKK")
    costs = {kind: dict.fromkeys(components, 0.0) for kind in ("R", "I", "C")}
    costs["C"].update(energy_market_DKK=float(energy.sum()),
                      grid_tariffs_DKK=float(tariffs.sum()),
                      penalty_DKK=float(penalty.sum()))
    members = []
    aggregate_net = np.zeros(n)
    hourly_payments = np.zeros(n)
    for member in community.members:
        cid = member.consumer_id
        local = {}
        for kind, result in (("R", reference[cid]), ("I", individual[cid]),
                             ("C", centralized.member_results[cid])):
            load = array(result.load_kW, f"{kind}/{cid} load")
            pv = array(result.pv_kW, f"{kind}/{cid} PV")
            deviation = array(result.deviation_kW, f"{kind}/{cid} deviation")
            check(deviation, np.abs(load - member.reference_load),
                  f"{kind}/{cid} absolute deviation")
            pv_cost = float(member.pv_marginal_cost * pv.sum())
            disutility = float(member.linear_disutility * deviation.sum())
            local[kind] = pv_cost + disutility
            costs[kind]["pv_generation_DKK"] += pv_cost
            costs[kind]["disutility_DKK"] += disutility
            if kind != "C":
                member_imp = array(result.import_kW, f"{kind}/{cid} import")
                member_exp = array(result.export_kW, f"{kind}/{cid} export")
                discount = 0.0 if kind == "R" else beta
                own_energy = float(np.dot(member.energy_price, member_imp - member_exp))
                own_tariffs = float((1 - discount) * (
                    member.import_tariff * member_imp + member.export_tariff * member_exp
                ).sum())
                own_penalty = (0.0 if kind == "R" else float(alpha * np.maximum(
                    member_imp - community.contract.individual_capacity_limit_kW[cid], 0
                ).sum()))
                costs[kind]["energy_market_DKK"] += own_energy
                costs[kind]["grid_tariffs_DKK"] += own_tariffs
                costs[kind]["penalty_DKK"] += own_penalty
                check(result.objective_DKK, own_energy + own_tariffs + own_penalty + local[kind],
                      f"{kind}/{cid} benchmark cost reconstruction")
        result = centralized.member_results[cid]
        net = array(result.net_exchange_kW, f"C/{cid} net exchange")
        charge = np.zeros(n) if result.charge_kW is None else array(result.charge_kW, "charge")
        discharge = (np.zeros(n) if result.discharge_kW is None
                     else array(result.discharge_kW, "discharge"))
        check(net, result.load_kW + charge - result.pv_kW - discharge,
              f"C/{cid} physical exchange")
        payments = internal * net
        payment = float(payments.sum())
        settled = payment + local["C"]
        gain_r = float(reference[cid].objective_DKK - settled)
        gain_i = float(individual[cid].objective_DKK - settled)
        members.append(dict(
            consumer_id=cid, archetype=member.archetype, slope_class=member.slope_class,
            has_pv=member.has_pv, has_battery=member.has_battery,
            reference_cost_DKK=float(reference[cid].objective_DKK),
            individual_cost_DKK=float(individual[cid].objective_DKK),
            net_energy_C_kWh=float(net.sum()), payment_C_DKK=payment,
            local_cost_C_DKK=local["C"], settled_cost_C_DKK=settled,
            gain_vs_R_DKK=gain_r, gain_vs_I_DKK=gain_i,
            individually_rational_vs_R=bool(gain_r >= -tolerance),
            individually_rational_vs_I=bool(gain_i >= -tolerance)))
        aggregate_net += net
        hourly_payments += payments

    check(aggregate_net, imp - exp, "community power balance")
    check(hourly_payments, internal * (imp - exp), "hourly payment aggregation")
    for kind in costs:
        costs[kind]["total_objective_DKK"] = float(sum(costs[kind].values()))
    check(costs["C"]["total_objective_DKK"], centralized.objective_DKK,
          "C objective reconstruction")
    total_payments = float(hourly_payments.sum())
    grid_bill = float(external.sum())
    budget = total_payments - grid_bill
    cap_rent = float(np.dot(np.maximum(internal - buy, 0.0), cap))
    check(budget, cap_rent, "manager surplus equals the cap rent")
    total_settled = float(sum(row["settled_cost_C_DKK"] for row in members))
    identity_residual = total_settled - centralized.objective_DKK - budget
    check(identity_residual, 0.0, "sum(member costs) = C objective + manager surplus")
    summary = dict(
        community=community.community, day=community.day, dt_hours=1.0,
        balance_dual_sign="Pi (P_import - P_export == sum(member net exchange))",
        tolerance=tolerance, total_payments_DKK=total_payments,
        external_energy_DKK=float(energy.sum()), external_tariffs_DKK=float(tariffs.sum()),
        external_penalty_DKK=float(penalty.sum()), external_bill_DKK=grid_bill,
        manager_surplus_DKK=budget, manager_budget_balanced=bool(abs(budget) <= tolerance),
        cap_rent_DKK=cap_rent,
        total_settled_member_cost_DKK=total_settled,
        centralized_objective_DKK=float(centralized.objective_DKK),
        worse_off_vs_R=[r["consumer_id"] for r in members if not r["individually_rational_vs_R"]],
        worse_off_vs_I=[r["consumer_id"] for r in members if not r["individually_rational_vs_I"]],
        accounting_identity_residual_DKK=float(identity_residual), validation_passed=True)
    hourly = [dict(
        hour=t + 1, internal_price_DKK_per_kWh=float(internal[t]),
        day_ahead_price_DKK_per_kWh=float(price[t]),
        discounted_import_price_DKK_per_kWh=float(buy[t]),
        discounted_export_price_DKK_per_kWh=float(sell[t]),
        import_kW=float(imp[t]), export_kW=float(exp[t]), cap_kW=float(cap[t]),
        exceedance_kW=float(excess[t]), payments_collected_DKK=float(hourly_payments[t]),
        external_bill_DKK=float(external[t]),
        manager_surplus_DKK=float(hourly_payments[t] - external[t])) for t in range(n)]
    return SettlementResult(members, hourly, costs, summary)


def print_settlement(result: SettlementResult) -> None:
    """Print daily member costs/benefits and manager receipts/costs in DKK."""
    print("\nQ1 - DUAL SETTLEMENT (DKK; positive gain means the member benefits)")
    print(f"{'Member':<12} {'R cost':>10} {'I cost':>10} {'C settled':>11} "
          f"{'Gain vs R':>11} {'Gain vs I':>11}")
    for row in result.members:
        print(f"{row['consumer_id']:<12} {row['reference_cost_DKK']:>10.2f} "
              f"{row['individual_cost_DKK']:>10.2f} {row['settled_cost_C_DKK']:>11.2f} "
              f"{row['gain_vs_R_DKK']:>11.2f} {row['gain_vs_I_DKK']:>11.2f}")
    s = result.summary
    print(f"Payments collected: {s['total_payments_DKK']:.2f} DKK")
    print(f"External grid bill: {s['external_bill_DKK']:.2f} DKK")
    print(f"Manager surplus:   {s['manager_surplus_DKK']:.2f} DKK")
    print(f"Budget balanced:   {s['manager_budget_balanced']}")
    print("Members worse off vs R:", ", ".join(s["worse_off_vs_R"]) or "none")
    print("Members worse off vs I:", ", ".join(s["worse_off_vs_I"]) or "none")
    print("Settlement validation: PASS")


def _write_csv(path, rows):
    """Write one table; column names retain the quantities and units."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_settlement(result: SettlementResult, output_dir: Path) -> None:
    """Write member/hourly/cost CSVs and a strict JSON summary; amounts are DKK."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = {
        "settlement_members.csv": result.members,
        "settlement_hourly.csv": result.hourly,
        "cost_breakdown.csv": [dict(model=kind, **costs) for kind, costs in result.costs.items()],
    }
    for name, rows in records.items():
        _write_csv(output_dir / name, rows)
    (output_dir / "settlement_summary.json").write_text(
        json.dumps(result.summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


# ==========================================================
# QUESTION 2: DYNAMIC PRICING, CAP ONLY
# ==========================================================

def analyse_dp(community, reference, individual, centralized, dp, *, tolerance=1e-5):
    """Analyse DP's shared meter, internal transfers and member participation.

    All intervals are one hour. Checks use absolute tolerance (rtol=0), in
    DKK for accounting and kW/kWh for physical quantities. Return the existing
    SettlementResult container, with DP-specific records; no C cap-rent identity
    is imposed. Prices and schedules need not equal C's, even at equal welfare.
    Optimistic LP responses may be nonunique; schedule differences alone do not
    establish a particular consumer's indifference.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive')
    ids = community.member_ids
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Community must have unique, nonempty member IDs')
    if centralized.model_type != 'C' or dp.model_type != 'DP':
        raise ValueError('DP analysis requires Model C and Model DP results')
    if dp.individual_rationality and not dp.budget_balance:
        raise ValueError('Individual rationality requires Budget Balance')
    if centralized.solver_status not in (None, GRB.OPTIMAL):
        raise ValueError('The centralized benchmark must be optimal')
    n = community.members[0].n_hours
    if any(member.n_hours != n for member in community.members):
        raise ValueError('All members must have the same horizon')
    for kind, results in (('R', reference), ('I', individual),
                          ('C', centralized.member_results), ('DP', dp.member_results)):
        if set(results) != set(ids) or any(results[cid].consumer_id != cid for cid in ids):
            raise ValueError(f'{kind}: result IDs do not match community members')

    def array(value, label):
        a = np.asarray(value, dtype=float)
        if a.shape != (n,) or not np.all(np.isfinite(a)):
            raise ValueError(f'{label}: expected {n} finite hourly values')
        return a

    def scalar(value, label):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f'{label}: expected a finite value')
        return value

    def check(actual, expected, label):
        if not np.allclose(actual, expected, atol=tolerance, rtol=0):
            raise ValueError(f'DP validation failed: {label}')

    price = array(community.energy_price, 'day-ahead price')
    internal = array(dp.internal_prices, 'DP internal price')
    c_price = array(centralized.balance_duals, 'C balance dual price')  # Pi, no sign flip.
    cap = array(community.contract.capacity_limit_kW, 'DSO capacity limit')
    if np.any(cap < 0):
        raise ValueError('DSO capacity limit must be nonnegative')
    discount = 1 - scalar(community.contract.tariff_discount_ratio, 'tariff discount')
    alpha = scalar(community.contract.penalty_DKK_per_kWh, 'penalty')
    buy = price + discount * community.import_tariff
    sell = price - discount * community.export_tariff
    delta = scalar(dp.price_bound_extension, 'price bound extension')
    if delta < 0:
        raise ValueError('Price bound extension must be non-negative')
    if np.any(internal < sell - delta - tolerance) or np.any(internal > buy + alpha + delta + tolerance):
        raise ValueError('DP internal prices violate configured price bounds')
    objectives = {
        'R': sum(scalar(reference[cid].objective_DKK, f'R/{cid} cost') for cid in ids),
        'I': sum(scalar(individual[cid].objective_DKK, f'I/{cid} cost') for cid in ids),
        'C': scalar(centralized.objective_DKK, 'C objective'),
        'DP': scalar(dp.objective_DKK, 'DP objective'),
    }
    efficiency_loss = objectives['DP'] - objectives['C']
    if efficiency_loss < -tolerance:
        raise ValueError('DP validation failed: DP costs less than the optimal C benchmark')

    # Reconstruct both community objectives with the same external tariff rule.
    costs, meters, local_costs = {}, {}, {}
    for kind, result in (('C', centralized), ('DP', dp)):
        imp = array(result.community_import_kW, f'{kind} import')
        exp = array(result.community_export_kW, f'{kind} export')
        if np.any(imp < -tolerance) or np.any(exp < -tolerance):
            raise ValueError(f'{kind}: community import and export must be nonnegative')
        excess = np.maximum(imp - cap, 0.0)
        check(array(result.community_exceedance_kW, f'{kind} exceedance'), excess,
              f'{kind} community exceedance')
        energy = price * (imp - exp)
        tariffs = discount * (community.import_tariff * imp + community.export_tariff * exp)
        penalty = alpha * excess
        external = energy + tariffs + penalty
        meters[kind] = dict(imp=imp, exp=exp, excess=excess, external=external)
        local_costs[kind] = {}
        aggregate_net = np.zeros(n)
        for member in community.members:
            cid = member.consumer_id
            own = result.member_results[cid]
            pv = array(own.pv_kW, f'{kind}/{cid} PV')
            deviation = array(own.deviation_kW, f'{kind}/{cid} deviation')
            load = array(own.load_kW, f'{kind}/{cid} load')
            net = array(own.net_exchange_kW, f'{kind}/{cid} net exchange')
            charge = np.zeros(n) if own.charge_kW is None else array(own.charge_kW, 'charge')
            discharge = (np.zeros(n) if own.discharge_kW is None
                         else array(own.discharge_kW, 'discharge'))
            check(net, load + charge - pv - discharge, f'{kind}/{cid} physical exchange')
            check(deviation, np.abs(load - member.reference_load),
                  f'{kind}/{cid} absolute deviation')
            local_costs[kind][cid] = (
                scalar(member.pv_marginal_cost * pv.sum(), f'{kind}/{cid} PV cost'),
                scalar(member.linear_disutility * deviation.sum(), f'{kind}/{cid} disutility'))
            aggregate_net += net
        check(aggregate_net, imp - exp, f'{kind} community power balance')
        costs[kind] = dict(
            energy_market_DKK=float(energy.sum()), grid_tariffs_DKK=float(tariffs.sum()),
            penalty_DKK=float(penalty.sum()),
            pv_generation_DKK=sum(v[0] for v in local_costs[kind].values()),
            disutility_DKK=sum(v[1] for v in local_costs[kind].values()))
        reconstructed = sum(costs[kind].values())
        check(reconstructed, objectives[kind], f'{kind} objective reconstruction')
        costs[kind]['total_objective_DKK'] = reconstructed

    members = []
    hourly_payments = np.zeros(n)
    for member in community.members:
        cid = member.consumer_id
        own = dp.member_results[cid]
        payments = internal * own.net_exchange_kW
        payment = float(payments.sum())
        pv_cost, disutility = local_costs['DP'][cid]
        settled = payment + pv_cost + disutility
        check(settled, scalar(own.objective_DKK, f'DP/{cid} cost'),
              f'{cid} settled member cost reconstruction')
        gain_r = float(reference[cid].objective_DKK - settled)
        gain_i = float(individual[cid].objective_DKK - settled)
        if dp.individual_rationality and gain_i < -tolerance:
            raise ValueError(f'DP + BB + IR validation failed: {cid} is worse off than Model I')
        members.append(dict(
            consumer_id=cid, archetype=member.archetype, slope_class=member.slope_class,
            has_pv=bool(member.has_pv), has_battery=bool(member.has_battery),
            reference_cost_DKK=float(reference[cid].objective_DKK),
            individual_cost_DKK=float(individual[cid].objective_DKK),
            payment_DP_DKK=payment, pv_generation_DP_DKK=pv_cost,
            disutility_DP_DKK=disutility, settled_cost_DP_DKK=settled,
            gain_vs_R_DKK=gain_r, gain_vs_I_DKK=gain_i,
            individually_rational_vs_R=bool(gain_r >= -tolerance),
            individually_rational_vs_I=bool(gain_i >= -tolerance),
            net_energy_DP_kWh=float(np.sum(own.net_exchange_kW))))
        hourly_payments += payments

    imp, exp = meters['DP']['imp'], meters['DP']['exp']
    excess, external = meters['DP']['excess'], meters['DP']['external']
    aggregate_net = np.sum([dp.member_results[cid].net_exchange_kW for cid in ids], axis=0)
    check(hourly_payments, internal * aggregate_net, 'hourly payment aggregation')
    total_payments = float(hourly_payments.sum())
    check(total_payments, sum(row['payment_DP_DKK'] for row in members), 'daily payment aggregation')
    external_bill = float(external.sum())
    surplus = total_payments - external_bill
    if dp.budget_balance:
        if np.any((imp > tolerance) & (exp > tolerance)):
            raise ValueError('DP + BB validation failed: simultaneous community import and export')
        check(surplus, 0.0, 'hard budget balance from actual prices and exchanges')
    total_settled = sum(row['settled_cost_DP_DKK'] for row in members)
    residual = float(total_settled - objectives['DP'] - surplus)
    check(residual, 0.0, 'sum(member costs) = DP objective + manager surplus')
    status = int(dp.solver_status) if dp.solver_status is not None else None
    status_names = {GRB.OPTIMAL: 'OPTIMAL', GRB.TIME_LIMIT: 'TIME_LIMIT',
                    GRB.SUBOPTIMAL: 'SUBOPTIMAL', GRB.INTERRUPTED: 'INTERRUPTED',
                    GRB.NODE_LIMIT: 'NODE_LIMIT', GRB.SOLUTION_LIMIT: 'SOLUTION_LIMIT'}
    gap = float(dp.mip_gap) if dp.mip_gap is not None else None
    if gap is not None and not np.isfinite(gap):
        gap = None  # Unavailable/infinite solver gaps are represented by JSON null.
    if gap is not None and gap < 0:
        raise ValueError('MIP gap must be nonnegative')
    difference = internal - c_price
    summary = dict(
        community=community.community, day=community.day,
        model_variant=('DP_budget_balance_ir' if dp.individual_rationality else
                       'DP_budget_balance' if dp.budget_balance else 'DP_cap_only'),
        dt_hours=1.0, tolerance=tolerance, relative_tolerance=0.0,
        units=dict(costs='DKK/day', prices='DKK/kWh', power='kW', energy='kWh/day', mip_gap='fraction'),
        objectives_DKK=objectives, efficiency_loss_DKK=efficiency_loss,
        objectives_equal_within_tolerance=bool(abs(efficiency_loss) <= tolerance),
        daily_import_kWh=float(imp.sum()), daily_export_kWh=float(exp.sum()),
        peak_import_kW=float(imp.max()), exceedance_kWh=float(excess.sum()),
        congested_hours=int(np.count_nonzero(excess > tolerance)),
        solver_status=status, solver_status_name=status_names.get(status, 'UNKNOWN' if status is None else f'STATUS_{status}'),
        mip_gap=gap, dp_proven_optimal=bool(status == GRB.OPTIMAL),
        max_absolute_price_difference_DKK_per_kWh=float(np.abs(difference).max()),
        mean_absolute_price_difference_DKK_per_kWh=float(np.abs(difference).mean()),
        total_payments_DKK=total_payments, external_bill_DKK=external_bill,
        external_energy_DKK=costs['DP']['energy_market_DKK'],
        external_tariffs_DKK=costs['DP']['grid_tariffs_DKK'],
        external_penalty_DKK=costs['DP']['penalty_DKK'],
        manager_surplus_DKK=surplus, manager_budget_balanced=bool(abs(surplus) <= tolerance),
        total_settled_member_cost_DKK=total_settled,
        worse_off_vs_R=[row['consumer_id'] for row in members if not row['individually_rational_vs_R']],
        worse_off_vs_I=[row['consumer_id'] for row in members if not row['individually_rational_vs_I']],
        accounting_identity_residual_DKK=residual, validation_passed=True,
        interpretation_note='Optimistic follower responses may be nonunique. Equal community costs do not imply equal prices or schedules. BB and IR are diagnostics only; no surplus is redistributed.')
    if dp.budget_balance:
        summary.update(budget_balance_enforced=True, budget_balance_validation_passed=True,
                       interpretation_note='Optimistic follower responses may be nonunique. Equal community costs do not imply equal prices or schedules. BB is enforced; IR remains diagnostic. No surplus is redistributed.')
    if delta != 0:
        summary['price_bound_extension_DKK_per_kWh'] = delta
    if dp.best_bound_DKK is not None:
        bound = float(dp.best_bound_DKK)
        summary['best_bound_DKK'] = bound if np.isfinite(bound) else None
    if dp.individual_rationality:
        summary.update(individual_rationality_enforced=True, individual_rationality_validation_passed=True,
                       ir_benchmark='I',
                       worse_off_vs_R_count=len(summary['worse_off_vs_R']),
                       interpretation_note='Optimistic follower responses may be nonunique. BB and IR against Model I are enforced. No surplus is redistributed.')
    hourly = [dict(
        hour=t + 1, day_ahead_price_DKK_per_kWh=float(price[t]),
        discounted_import_price_DKK_per_kWh=float(buy[t]),
        discounted_export_price_DKK_per_kWh=float(sell[t]),
        c_dual_price_DKK_per_kWh=float(c_price[t]),
        dp_internal_price_DKK_per_kWh=float(internal[t]),
        dp_minus_c_price_DKK_per_kWh=float(difference[t]),
        dp_import_kW=float(imp[t]), dp_export_kW=float(exp[t]),
        c_import_kW=float(meters['C']['imp'][t]), c_export_kW=float(meters['C']['exp'][t]),
        cap_kW=float(cap[t]), dp_exceedance_kW=float(excess[t]),
        member_net_exchange_kW=float(aggregate_net[t]),
        payments_collected_DKK=float(hourly_payments[t]), external_bill_DKK=float(external[t]),
        manager_surplus_DKK=float(hourly_payments[t] - external[t])) for t in range(n)]
    return SettlementResult(members, hourly, costs, summary)


def validate_dp_responses(community, dp, *, tolerance=1e-5):
    """Check each selected schedule physically and against an independent optimum."""
    rows = []
    for member in community.members:
        own = dp.member_results[member.consumer_id]
        physical = _fixed_price_member_metrics(
            member, own, dp.internal_prices, 'DP', tolerance=tolerance,
            objective_tolerance=tolerance)
        independent = solve_fixed_price_member(member, dp.internal_prices)
        gap = float(own.objective_DKK-independent.objective_DKK)
        if abs(gap) > tolerance:
            raise ValueError(f'{member.consumer_id}: selected schedule is not follower-optimal')
        rows.append(dict(consumer_id=member.consumer_id,
                         maximum_physical_violation=physical['maximum_constraint_violation'],
                         follower_gap_DKK=gap))
    return rows


def soft_ir_report_payload(community, base, diagnosis, solution, *, tolerance=1e-5):
    """Reconstruct a soft-IR checkpoint for plotting; costs DKK, hourly powers kW.

    No optimization is run. Actual physical schedules, meter accounting and
    bills are checked against the saved diagnosis and matched R/I references.
    This supports existing .sol checkpoints without changing their model.
    """
    if not diagnosis.get('validation_passed'):
        raise ValueError('Soft-IR diagnosis did not pass validation')
    n = community.members[0].n_hours
    def series(name):
        try:
            result = np.array([solution[f'{name}[{t}]'] for t in range(n)], dtype=float)
        except KeyError as exc:
            raise ValueError(f'Incomplete soft-IR checkpoint: {exc}') from exc
        if not np.all(np.isfinite(result)):
            raise ValueError('Nonfinite checkpoint values')
        return result
    prices = series('internal_price')
    base_members = {r['consumer_id']:r for r in base['members']}
    diagnosed = {r['consumer_id']:r for r in diagnosis['members']}
    if set(base_members) != set(community.member_ids) or set(diagnosed) != set(base_members):
        raise ValueError('Checkpoint and report member IDs differ')
    members, net_total, local_total, payments = [], np.zeros(n), 0., 0.
    for member in community.members:
        cid = member.consumer_id
        load, pv, dev = (series(f'{cid}_{name}') for name in ['load','pv','deviation'])
        charge = series(f'{cid}_charge') if member.has_battery else np.zeros(n)
        discharge = series(f'{cid}_discharge') if member.has_battery else np.zeros(n)
        soc = (np.array([solution[f'{cid}_soc[{t}]'] for t in range(n+1)])
               if member.has_battery else None)
        net = load+charge-discharge-pv
        local = float(member.pv_marginal_cost*pv.sum()+member.linear_disutility*dev.sum())
        payment = float(prices@net); bill = payment+local
        own = ReferenceResult(cid,bill,load,pv,np.maximum(net,0),np.maximum(-net,0),net,dev,
                              soc,charge if member.has_battery else None,
                              discharge if member.has_battery else None)
        _fixed_price_member_metrics(member,own,prices,'soft-IR checkpoint',
                                    tolerance=tolerance,objective_tolerance=tolerance)
        ref = base_members[cid]
        if abs(bill-diagnosed[cid]['settled_cost_DKK']) > tolerance:
            raise ValueError('Soft-IR checkpoint does not match the diagnosis')
        benchmark_key = {'R': 'reference_cost_DKK', 'I': 'individual_cost_DKK'}[diagnosis.get('ir_benchmark', 'R')]
        if abs(ref[benchmark_key]-diagnosed[cid]['reference_cost_DKK']) > tolerance:
            raise ValueError('Soft-IR outside option differs from the selected base case')
        members.append(dict(consumer_id=cid,slope_class=member.slope_class,
                            has_pv=bool(member.has_pv),has_battery=bool(member.has_battery),
                            reference_cost_DKK=ref['reference_cost_DKK'],
                            individual_cost_DKK=ref['individual_cost_DKK'],
                            settled_cost_DP_DKK=bill,payment_DP_DKK=payment,
                            gain_vs_R_DKK=ref['reference_cost_DKK']-bill,
                            gain_vs_I_DKK=ref['individual_cost_DKK']-bill))
        net_total += net; local_total += local; payments += payment
    imp, exp, excess = series('community_import'),series('community_export'),series('community_exceedance')
    cap = np.asarray(community.contract.capacity_limit_kW)
    if not np.allclose(imp-exp,net_total,atol=tolerance,rtol=0):
        raise ValueError('Checkpoint community balance failed')
    if np.any(np.minimum(imp,exp)>tolerance) or not np.allclose(excess,np.maximum(imp-cap,0),atol=tolerance,rtol=0):
        raise ValueError('Checkpoint external accounting failed')
    beta = community.contract.tariff_discount_ratio
    buy = community.energy_price+(1-beta)*community.import_tariff
    sell = community.energy_price-(1-beta)*community.export_tariff
    if np.any(prices<sell-tolerance) or np.any(prices>buy+community.contract.penalty_DKK_per_kWh+tolerance):
        raise ValueError('Checkpoint price bounds differ from the selected contract')
    external = buy*imp-sell*exp+community.contract.penalty_DKK_per_kWh*excess
    cost = float(external.sum()+local_total)
    if abs(cost-diagnosis['actual_community_cost_DKK'])>tolerance or abs(payments-external.sum())>tolerance:
        raise ValueError('Checkpoint cost or budget does not match the diagnosis')
    hourly = [dict(base['hourly'][t],dp_internal_price_DKK_per_kWh=float(prices[t]),
                   dp_import_kW=float(imp[t]),dp_export_kW=float(exp[t]),
                   dp_exceedance_kW=float(excess[t])) for t in range(n)]
    summary = dict(community=community.community,day=community.day,
                   model_variant='DP_budget_balance_soft_ir',tolerance=tolerance,
                   objectives_DKK=dict(base['summary']['objectives_DKK'],DP=cost),
                   manager_surplus_DKK=float(payments-external.sum()),
                   total_payments_DKK=payments,external_bill_DKK=float(external.sum()),
                   efficiency_loss_DKK=cost-base['summary']['objectives_DKK']['C'],
                   peak_import_kW=float(imp.max()),daily_import_kWh=float(imp.sum()),
                   exceedance_kWh=float(excess.sum()),optimality_certified=False,
                   dp_proven_optimal=False,solver_status_name=diagnosis['solver_status_name'],
                   budget_balance_enforced=True,individual_rationality_enforced=False,
                   manager_budget_balanced=True,validation_passed=True,
                   mip_gap=None,best_bound_DKK=None,
                   IR_slack_lower_bound_DKK=diagnosis.get('best_bound_DKK'),
                   IR_slack_objective_DKK=diagnosis.get('best_total_ir_slack_DKK'),
                   IR_slack_mip_gap=diagnosis.get('mip_gap'),
                   worse_off_vs_R=[r['consumer_id'] for r in members if r['gain_vs_R_DKK'] < -tolerance],
                   worse_off_vs_I=[r['consumer_id'] for r in members if r['gain_vs_I_DKK'] < -tolerance])
    return dict(summary=summary,members=members,hourly=hourly)


def load_dp_report_data(community, results_dir):
    """Load matched study/checkpoint outputs and export an auditable report dataset.

    results_dir is the day folder, e.g. results/base/d1. No solves or changes to
    source results occur. Files for a different day, membership or cap are rejected.
    """
    import hashlib
    root = Path(results_dir)
    dp = root/'DP'; study_dir = dp/'cap_study'
    factor = float(community.contract.capacity_limit_daily_energy_factor)
    point = study_dir/f'f_{factor:g}'
    study = json.loads((study_dir/'study.json').read_text())
    paths = {'cap_only':point/'cap_only.json','BB':point/'budget_balance.json'}
    hard_ir = next((r for r in study['rows'] if r['variant']=='BB_IR'
                    and np.isclose(r['cap_factor'],factor)),None)
    if hard_ir is not None and hard_ir['community_cost_DKK'] is not None:
        paths['BB_IR'] = point/'budget_balance_ir.json'
    cases = {name:json.loads(path.read_text()) for name,path in paths.items()}
    for variant,case in cases.items():
        summary = case['summary']
        if not summary.get('validation_passed'):
            raise ValueError('Report input did not pass its model validation')
        ledger = next((r for r in study['rows'] if r['variant']==variant
                       and np.isclose(r['cap_factor'],factor)),None)
        if ledger is None or ledger['community_cost_DKK'] is None:
            raise ValueError('Saved case has no matching feasible outcome in the study ledger')
        if abs(ledger['community_cost_DKK']-summary['objectives_DKK']['DP'])>1e-5:
            raise ValueError('Saved case cost differs from the study ledger')
        if summary['day']!=community.day or summary['community']!=community.community:
            raise ValueError('Report inputs belong to a different day/community')
        hours = sorted(case['hourly'],key=lambda r:r['hour'])
        if [r['hour'] for r in hours] != list(range(1,len(community.energy_price)+1)):
            raise ValueError('Report inputs have inconsistent hours')
        case['hourly'] = hours
        if not np.allclose([r['cap_kW'] for r in hours],community.contract.capacity_limit_kW,rtol=0,atol=1e-5):
            raise ValueError('Report cap differs from the selected contract')
        if not np.allclose([r['day_ahead_price_DKK_per_kWh'] for r in hours],community.energy_price,rtol=0,atol=1e-5):
            raise ValueError('Report prices belong to another day')
        discount=1-community.contract.tariff_discount_ratio
        for key,expected in [('discounted_import_price_DKK_per_kWh',community.energy_price+discount*community.import_tariff),
                             ('discounted_export_price_DKK_per_kWh',community.energy_price-discount*community.export_tariff)]:
            if not np.allclose([r[key] for r in hours],expected,rtol=0,atol=1e-5):
                raise ValueError('Report tariff differs from the selected contract')
    reference = {m['consumer_id']:m for m in cases['cap_only']['members']}
    if set(reference)!=set(community.member_ids):
        raise ValueError('Report member IDs differ from the selected community')
    for case in cases.values():
        members={m['consumer_id']:m for m in case['members']}
        if set(members)!=set(reference):raise ValueError('Report cases have different members')
        for cid in reference:
            for key in ['reference_cost_DKK','individual_cost_DKK']:
                if abs(members[cid][key]-reference[cid][key])>1e-5:
                    raise ValueError('Report cases use different R/I outside options')
    diag_dir = dp/'diagnostics/bb_ir_I_delta_0'
    if not diag_dir.exists():
        diag_dir = dp/'diagnostics/bb_ir_delta_0'
    paths.update(diagnosis=diag_dir/'diagnosis.json',soft_solution=diag_dir/'ir_slack_best.sol',
                 study=study_dir/'study.json',ranges=study_dir/'response_ranges.csv')
    diagnosis = json.loads(paths['diagnosis'].read_text())
    values = {}
    for line in paths['soft_solution'].read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            name,value = line.split(); values[name] = float(value)
    cases['soft_IR'] = soft_ir_report_payload(community,cases['cap_only'],diagnosis,values)
    with paths['ranges'].open(newline='') as f:
        ranges = list(csv.DictReader(f))
    if len(ranges)!=len(community.member_ids)*len(community.energy_price):
        raise ValueError('Incomplete response-range table')
    bills = {r['consumer_id']:r['settled_cost_DP_DKK'] for r in cases['cap_only']['members']}
    price_hash = hashlib.sha256(np.array([r['dp_internal_price_DKK_per_kWh']
                  for r in cases['cap_only']['hourly']],dtype='<f8').tobytes()).hexdigest()
    for row in ranges:
        if row.get('price_vector_sha256') and row['price_vector_sha256']!=price_hash:
            raise ValueError('Response ranges belong to a different posted price vector')
        if row['consumer_id'] not in bills or abs(float(row['optimal_bill_DKK'])-bills[row['consumer_id']])>1e-5:
            raise ValueError('Response ranges do not match the selected follower bills')
    folder = dp/'report'; folder.mkdir(parents=True,exist_ok=True)
    provenance = {key:dict(path=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                  for key,path in paths.items()}
    payload = dict(cases=cases,study=study,ranges=ranges,sources=provenance,base_factor=factor,
                   interpretation='Selected incumbents are not certified optima; soft-IR slack bounds concern losses, not community cost.')
    (folder/'selected_runs.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    rows=[]
    for variant,case in cases.items():
        summary=case['summary'];members=case['members']
        rows.append(dict(variant=variant,cost_DKK=summary['objectives_DKK']['DP'],
                         manager_surplus_DKK=summary['manager_surplus_DKK'],
                         total_loss_vs_I_DKK=sum(max(0,-m['gain_vs_I_DKK']) for m in members),
                         losers_vs_R=len(summary['worse_off_vs_R']),losers_vs_I=len(summary['worse_off_vs_I']),
                         peak_import_kW=summary['peak_import_kW'],exceedance_kWh=summary['exceedance_kWh']))
    _write_csv(folder/'base_comparison.csv',rows)
    export_dp_report_tables(payload,folder)
    return payload


def export_dp_report_tables(payload, output_dir):
    """Generate LaTeX table bodies from the same selected data as the figures."""
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    cases=payload['cases']; rows=[]
    def number(v):return '--' if v is None else f'{0. if abs(v)<1e-5 else v:.2f}'
    for key,label in [('cap_only','C-supported DP'),('BB','DP+BB'),('BB_IR','DP+BB+IR'),('soft_IR','Soft IR')]:
        if key=='BB_IR' and key not in cases:
            rows.append(r'DP+BB+IR & -- & -- & -- & -- & -- \\')
            continue
        c=cases[key];s=c['summary'];m=c['members']
        values=[label,number(s['objectives_DKK']['DP']),number(s['manager_surplus_DKK']),
                number(sum(max(0,-r['gain_vs_I_DKK']) for r in m)),
                f"{len(s['worse_off_vs_R'])}/{len(s['worse_off_vs_I'])}",number(s['peak_import_kW'])]
        rows.append(' & '.join(values)+r' \\')
    base='\n'.join([r'\begin{tabular}{lrrrrr}',r'\toprule',
                    r'Variant & Cost & $B$ & Losses vs I & Losers R/I & Peak\\',r'\midrule',
                    *rows,r'\bottomrule',r'\end{tabular}'])+'\n'
    (folder/'base_comparison.tex').write_text(base)
    study=payload['study']['rows'];caps=[]
    names={'PROVEN_INFEASIBLE':'Impossible','UNRESOLVED':'Unresolved',
           'OPTIMAL_CERTIFICATE':'Optimal witness','FEASIBLE_INCUMBENT':'Feasible witness'}
    for f in sorted({r['cap_factor'] for r in study}):
        rs={r['variant']:r for r in study if r['cap_factor']==f}
        vals=[f'{f:g}',number(rs['cap_only']['cap_kW']),number(rs['cap_only']['community_cost_DKK']),
              number(rs['BB']['community_cost_DKK']),names[rs['BB_IR']['outcome']]]
        caps.append(' & '.join(vals)+r' \\')
    cap='\n'.join([r'\begin{tabular}{rrrrl}',r'\toprule',
                   r'$f$ & Cap [kW] & C cost [DKK] & BB cost [DKK] & BB+IR vs I\\',
                   r'\midrule',*caps,r'\bottomrule',r'\end{tabular}'])+'\n'
    (folder/'cap_comparison.tex').write_text(cap)


def dp_study_row(analysis, factor, variant, *, outcome, method, lower_bound=None,
                 runtime=None, optimality_certified=False):
    """One comparable contract-study row; losses use actual settled bills."""
    s = analysis.summary
    return dict(cap_factor=float(factor), cap_kW=float(analysis.hourly[0]['cap_kW']),
                variant=variant, outcome=outcome, method=method,
                community_cost_DKK=s['objectives_DKK']['DP'], C_cost_DKK=s['objectives_DKK']['C'],
                R_cost_DKK=s['objectives_DKK']['R'], I_cost_DKK=s['objectives_DKK']['I'],
                lower_bound_DKK=lower_bound, runtime_seconds=runtime,
                mip_gap=s['mip_gap'], optimality_certified=bool(optimality_certified),
                efficiency_loss_DKK=s['efficiency_loss_DKK'], manager_surplus_DKK=s['manager_surplus_DKK'],
                peak_import_kW=s['peak_import_kW'], daily_import_kWh=s['daily_import_kWh'],
                exceedance_kWh=s['exceedance_kWh'],
                total_loss_vs_R_DKK=sum(max(0., -m['gain_vs_R_DKK']) for m in analysis.members),
                maximum_loss_vs_R_DKK=max(max(0., -m['gain_vs_R_DKK']) for m in analysis.members),
                total_loss_vs_I_DKK=sum(max(0., -m['gain_vs_I_DKK']) for m in analysis.members),
                losers_vs_R=len(s['worse_off_vs_R']), losers_vs_I=len(s['worse_off_vs_I']))


def export_dp_study(rows, ranges, records, output_dir):
    """Checkpoint the complete selected rows, raw response ranges and search metadata."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    _write_csv(folder / 'comparison.csv', [{k:row.get(k) for k in keys} for row in rows])
    if ranges:
        _write_csv(folder / 'response_ranges.csv', ranges)
    (folder / 'study.json').write_text(json.dumps(
        dict(rows=rows, searches=records,
             hypothesis='Cap relaxation improves affordability but may weaken import limitation; participation is not implied by aggregate savings.',
             interpretation='Certificates prove existence or impossibility as stated. A time-limited incumbent is an upper bound; no incumbent is unresolved unless infeasibility is certified.',
             fixed_day=True, fixed_discount=True, fixed_penalty=True, price_bound_extension=0),
        indent=2, allow_nan=False)+'\n', encoding='utf-8')


def export_dp_analysis(analysis, output_dir):
    """Write all validated DP results to one strict JSON file in the DP directory."""
    payload = dict(summary=dict(analysis.summary, cost_breakdown=analysis.costs),
                   hourly=analysis.hourly, members=analysis.members)
    content = json.dumps(payload, indent=2, allow_nan=False) + '\n'
    output_dir = Path(output_dir)
    delta = float(analysis.summary.get('price_bound_extension_DKK_per_kWh', 0.0))
    if not np.isfinite(delta) or delta < 0:
        raise ValueError('Price bound extension must be finite and non-negative')
    if delta != 0:
        label = str(delta).removesuffix('.0').replace('.', 'p')
        output_dir = output_dir / 'price_bound_sensitivity' / f'delta_{label}'
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = analysis.summary['model_variant'].removeprefix('DP_') + '.json'
    output_path = output_dir / filename
    output_path.write_text(content, encoding='utf-8')
    return output_path


# ==========================================================
# CONTRACT SENSITIVITY METRICS AND EXPORTS
# ==========================================================

def analyse_contract_sensitivity(community, reference, individual, centralized, settlement, dimension, value):
    """Return three rows with explicit metering and contract-exceedance definitions."""
    rows = []
    cap = np.asarray(community.contract.capacity_limit_kW)
    r_cost = settlement.costs["R"]["total_objective_DKK"]
    i_cost = settlement.costs["I"]["total_objective_DKK"]
    for kind, results in (("R", reference), ("I", individual),
                           ("C", centralized.member_results)):
        if kind == "C":
            imp = centralized.community_import_kW
            exp = centralized.community_export_kW
        else:
            imp = np.sum([results[cid].import_kW for cid in community.member_ids], axis=0)
            exp = np.sum([results[cid].export_kW for cid in community.member_ids], axis=0)
        net_import = np.maximum(imp - exp, 0)
        aggregate_excess = np.maximum(imp - cap, 0)
        individual_excess = (float(sum(np.maximum(
            results[cid].import_kW - community.contract.individual_capacity_limit_kW[cid], 0
        ).sum() for cid in community.member_ids)) if kind == "I" else None)
        s = settlement.summary
        row = dict(
            dimension=dimension, parameter_value=float(value), model=kind,
            discount=community.contract.tariff_discount_ratio,
            cap_factor=community.contract.capacity_limit_daily_energy_factor,
            cap_min_kW=float(cap.min()), cap_max_kW=float(cap.max()),
            penalty_DKK_per_kWh=community.contract.penalty_DKK_per_kWh,
            **settlement.costs[kind],
            savings_vs_R_DKK=r_cost - settlement.costs[kind]["total_objective_DKK"],
            savings_vs_I_DKK=i_cost - settlement.costs[kind]["total_objective_DKK"],
            metered_daily_import_kWh=float(imp.sum()),
            metered_peak_import_kW=float(imp.max()),
            aggregate_metered_exceedance_kWh=float(aggregate_excess.sum()),
            aggregate_metered_exceedance_hours=int(np.count_nonzero(aggregate_excess > 1e-6)),
            net_feeder_peak_import_kW=float(net_import.max()),
            net_feeder_exceedance_kWh=float(np.maximum(net_import - cap, 0).sum()),
            individual_contract_exceedance_kWh=individual_excess,
            community_contract_exceedance_kWh=float(aggregate_excess.sum()) if kind == "C" else None,
            cap_binding_hours=int(np.count_nonzero(np.abs(imp - cap) <= 1e-6)),
            total_absolute_load_deviation_kWh=float(sum(r.deviation_kW.sum() for r in results.values())),
            manager_surplus_DKK=s["manager_surplus_DKK"] if kind == "C" else None,
            manager_budget_balanced=s["manager_budget_balanced"] if kind == "C" else None,
            members_not_worse_off_vs_R=len(community.members) - len(s["worse_off_vs_R"]) if kind == "C" else None,
            members_not_worse_off_vs_I=len(community.members) - len(s["worse_off_vs_I"]) if kind == "C" else None,
            worst_member_gain_vs_R_DKK=min(r["gain_vs_R_DKK"] for r in settlement.members) if kind == "C" else None,
            worst_member_gain_vs_I_DKK=min(r["gain_vs_I_DKK"] for r in settlement.members) if kind == "C" else None)
        rows.append(row)
    return rows


def export_contract_sensitivity(rows, members, report, output_dir):
    """Save the combined Q1 study tables and parameters under output_dir.

    rows contains R/I/C metrics (DKK/day, kW and kWh/day); members contains
    per-member costs and gains at every sampled value. report records the
    actual contract values, break-even brackets and validation diagnostics.
    No separate copy of each point's settlement files is needed.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "metrics.csv", rows)
    _write_csv(output_dir / "member_benefits.csv", members)
    (output_dir / "study.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _fixed_price_member_metrics(
    member: InputData,
    result: ReferenceResult,
    prices: np.ndarray,
    scenario_id: object,
    *,
    tolerance: float,
    objective_tolerance: float,
) -> dict:
    """Validate one fixed-price response and calculate its daily metrics."""
    cid = member.consumer_id
    n = member.n_hours

    def hourly(values, label):
        array = np.asarray(values, dtype=float)
        if array.shape != (n,) or not np.all(np.isfinite(array)):
            raise ValueError(
                f"Scenario {scenario_id}, consumer {cid}: {label} must contain "
                f"{n} finite hourly values"
            )
        return array

    if result.consumer_id != cid:
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}: result ID is "
            f"{result.consumer_id!r}"
        )

    if member.reference_load is None or member.min_daily_energy_kWh is None:
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}: reference profile and "
            "minimum daily energy are required"
        )
    if member.load_lower_kWh is None or member.load_upper_kWh is None:
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}: hourly load bounds are required"
        )
    if member.linear_disutility is None:
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}: linear disutility is required"
        )

    load = hourly(result.load_kW, "load")
    pv = hourly(result.pv_kW, "PV generation")
    net = hourly(result.net_exchange_kW, "net exchange")
    imports = hourly(result.import_kW, "member import")
    exports = hourly(result.export_kW, "member export")
    deviation = hourly(result.deviation_kW, "load deviation")
    reference = hourly(member.reference_load, "reference load")
    lower = hourly(member.load_lower_kWh, "load lower bound")
    upper = hourly(member.load_upper_kWh, "load upper bound")
    pv_available = hourly(member.pv_available, "PV availability")

    if member.has_battery:
        if result.soc_kWh is None or result.charge_kW is None or result.discharge_kW is None:
            raise ValueError(
                f"Scenario {scenario_id}, consumer {cid}: battery response is incomplete"
            )
        soc = np.asarray(result.soc_kWh, dtype=float)
        if soc.shape != (n + 1,) or not np.all(np.isfinite(soc)):
            raise ValueError(
                f"Scenario {scenario_id}, consumer {cid}: battery SOC must contain "
                f"{n + 1} finite values"
            )
        charge = hourly(result.charge_kW, "battery charging")
        discharge = hourly(result.discharge_kW, "battery discharging")
    else:
        soc = None
        charge = np.zeros(n)
        discharge = np.zeros(n)

    violations: dict[str, float] = {}

    def record(label, amount):
        value = float(np.max(np.maximum(np.asarray(amount, dtype=float), 0.0)))
        violations[label] = value

    reconstructed_deviation = np.abs(load - reference)
    deviation_residual = deviation - reconstructed_deviation
    deviation_difference = np.abs(deviation_residual)
    deviation_error = float(np.max(deviation_difference))
    if deviation_error > tolerance:
        t = int(np.argmax(deviation_difference))
        direction = (
            "solver absolute deviation exceeds reconstructed absolute deviation"
            if deviation_residual[t] > 0
            else "solver absolute deviation is below reconstructed absolute deviation"
        )
        solver_tolerance = result.solver_feasibility_tolerance
        solver_tolerance_text = (
            f"{solver_tolerance:.17g}"
            if solver_tolerance is not None
            else "unavailable"
        )
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}, hour {t + 1}: absolute "
            "load deviation mismatch; "
            f"optimized load={load[t]:.17g} kW; "
            f"reference load={reference[t]:.17g} kW; "
            f"solver absolute deviation variable={deviation[t]:.17g} kW; "
            f"reconstructed absolute deviation={reconstructed_deviation[t]:.17g} kW; "
            f"absolute difference={deviation_error:.17g} kW; "
            f"direction={direction}; "
            f"validation tolerance={tolerance:.17g} kW; "
            f"Gurobi FeasibilityTol={solver_tolerance_text}"
        )

    record("hourly load lower bound", lower - load)
    record("hourly load upper bound", load - upper)
    record(
        "minimum daily energy",
        [float(member.min_daily_energy_kWh) - float(np.sum(load))],
    )
    record("nonnegative PV generation", -pv)
    record("PV availability", pv - pv_available)
    violations["absolute load deviation"] = deviation_error
    record("nonnegative deviation", -deviation)
    record("member import", -imports)
    record("member export", -exports)
    record("member net-exchange balance", np.abs(net - (load + charge - pv - discharge)))
    record("member import/export balance", np.abs(net - (imports - exports)))
    if member.max_import_kW is not None:
        record("individual import connection limit", net - member.max_import_kW)
    if member.max_export_kW is not None:
        record("individual export connection limit", -member.max_export_kW - net)

    if member.has_battery:
        capacity = float(member.battery_capacity_kWh)
        record("battery state-of-charge lower bound", -soc)
        record("battery state-of-charge upper bound", soc - capacity)
        record("battery charging lower bound", -charge)
        record(
            "battery charging upper bound",
            charge - float(member.battery_max_charge_kW),
        )
        record("battery discharging lower bound", -discharge)
        record(
            "battery discharging upper bound",
            discharge - float(member.battery_max_discharge_kW),
        )
        record(
            "initial battery state of charge",
            [abs(float(soc[0]) - float(member.battery_initial_soc_kWh))],
        )
        expected_soc = (
            soc[:-1]
            + float(member.battery_charging_efficiency) * charge
            - discharge / float(member.battery_discharging_efficiency)
        )
        record("battery state-of-charge dynamics", np.abs(soc[1:] - expected_soc))
        record("cyclic terminal state of charge", [abs(float(soc[-1] - soc[0]))])

    max_violation_name, max_violation = max(violations.items(), key=lambda item: item[1])
    if max_violation > tolerance:
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}: {max_violation_name} "
            f"violation {max_violation:.6g} exceeds tolerance {tolerance:g}"
        )

    dt_hours = 1.0
    reference_energy = float(np.sum(reference) * dt_hours)
    actual_energy = float(np.sum(load) * dt_hours)
    absolute_deviation = float(np.sum(np.abs(load - reference)) * dt_hours)
    net_energy = float(np.sum(net) * dt_hours)
    pv_energy = float(np.sum(pv) * dt_hours)
    charging_energy = float(np.sum(charge) * dt_hours)
    discharging_energy = float(np.sum(discharge) * dt_hours)

    internal_payment = float(np.dot(prices, net) * dt_hours)
    pv_cost = float(member.pv_marginal_cost * pv_energy)
    disutility_cost = float(member.linear_disutility * absolute_deviation)
    objective = internal_payment + pv_cost + disutility_cost
    if not np.isclose(
        objective,
        float(result.objective_DKK),
        atol=objective_tolerance,
        rtol=0,
    ):
        raise ValueError(
            f"Scenario {scenario_id}, consumer {cid}: independently calculated "
            f"objective {objective:.9f} DKK does not match LP objective "
            f"{float(result.objective_DKK):.9f} DKK"
        )

    return {
        "consumer_id": cid,
        "daily_reference_energy_kWh": reference_energy,
        "daily_actual_consumption_kWh": actual_energy,
        "total_absolute_load_deviation_kWh": absolute_deviation,
        "daily_net_electricity_exchange_kWh": net_energy,
        "peak_member_import_kW": float(np.max(imports)),
        "total_pv_generation_kWh": pv_energy,
        "total_battery_charging_kWh": charging_energy,
        "total_battery_discharging_kWh": discharging_energy,
        "internal_electricity_payment_DKK": internal_payment,
        "pv_production_cost_DKK": pv_cost,
        "disutility_cost_DKK": disutility_cost,
        "total_member_objective_DKK": objective,
        "maximum_constraint_violation": max_violation,
        "maximum_constraint_violation_name": max_violation_name,
    }


def evaluate_fixed_prices_under_uncertainty(
    community: CommunityData,
    prices: np.ndarray,
    scenarios: Sequence[Mapping],
    *,
    response_mode: str = "independent",
    optimal_face_tolerance_DKK: float = 1e-6,
    tolerance: float = 1e-6,
    objective_tolerance: float = 1e-5,
    evaluation_context: str = "fixed-price evaluation",
) -> dict:
    """Evaluate independent and requested community responses at fixed prices.

    Scenarios contain ``id``, ``probability``, and ``members`` (an iterable or
    consumer-ID mapping of scenario-specific :class:`InputData`). Independent
    responses remain the legacy top-level result; evaluated response methods
    are also available under each scenario's ``responses`` mapping.
    """
    if response_mode not in {
        "independent", "optimistic", "pessimistic", "both", "all"
    }:
        raise ValueError(
            "response_mode must be 'independent', 'optimistic', 'pessimistic', "
            "'both', or 'all'"
        )
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Constraint tolerance must be finite and positive")
    if not np.isfinite(objective_tolerance) or objective_tolerance <= 0:
        raise ValueError("Objective tolerance must be finite and positive")
    if not np.isfinite(optimal_face_tolerance_DKK) or optimal_face_tolerance_DKK < 0:
        raise ValueError("Optimal-face tolerance must be finite and nonnegative")
    if not community.members:
        raise ValueError("Community must contain at least one member")

    community_ids = [member.consumer_id for member in community.members]
    if len(community_ids) != len(set(community_ids)):
        raise ValueError("Community consumer IDs must be unique")
    n = community.members[0].n_hours
    if any(member.n_hours != n for member in community.members):
        raise ValueError("All community members must have the same hourly horizon")

    prices = np.asarray(prices, dtype=float)
    if prices.shape != (n,):
        raise ValueError(f"Prices must contain exactly {n} hourly values")
    if not np.all(np.isfinite(prices)):
        raise ValueError("Prices must be finite")

    try:
        scenario_list = list(scenarios)
    except TypeError as exc:
        raise ValueError("At least one scenario must be supplied") from exc
    if not scenario_list:
        raise ValueError("At least one scenario must be supplied")

    prepared = []
    scenario_ids = set()
    probabilities = []
    expected_ids = set(community_ids)
    for index, scenario in enumerate(scenario_list):
        if not isinstance(scenario, Mapping):
            raise ValueError(f"Scenario {index} must be a mapping")
        scenario_id = scenario.get("id", index)
        try:
            if scenario_id in scenario_ids:
                raise ValueError(f"Duplicate scenario ID {scenario_id!r}")
            scenario_ids.add(scenario_id)
        except TypeError as exc:
            raise ValueError(f"Scenario {index} ID must be hashable") from exc

        probability = float(scenario.get("probability", np.nan))
        if not np.isfinite(probability) or probability < 0:
            raise ValueError(
                f"Scenario {scenario_id}: probability must be finite and nonnegative"
            )
        probabilities.append(probability)

        scenario_members = scenario.get("members")
        if isinstance(scenario_members, Mapping):
            member_values = list(scenario_members.values())
            mapping_ids = set(scenario_members)
        else:
            try:
                member_values = list(scenario_members)
            except TypeError as exc:
                raise ValueError(
                    f"Scenario {scenario_id}: members must be an iterable or mapping"
                ) from exc
            mapping_ids = None
        if any(not isinstance(member, InputData) for member in member_values):
            raise ValueError(
                f"Scenario {scenario_id}: every member must be an InputData object"
            )
        member_ids = [member.consumer_id for member in member_values]
        if len(member_ids) != len(set(member_ids)):
            raise ValueError(f"Scenario {scenario_id}: consumer IDs must be unique")
        if set(member_ids) != expected_ids:
            raise ValueError(
                f"Scenario {scenario_id}: members do not match the community; "
                f"missing={expected_ids - set(member_ids)}, "
                f"extra={set(member_ids) - expected_ids}"
            )
        if mapping_ids is not None and mapping_ids != expected_ids:
            raise ValueError(
                f"Scenario {scenario_id}: member mapping keys must match consumer IDs"
            )
        if any(member.n_hours != n for member in member_values):
            raise ValueError(
                f"Scenario {scenario_id}: all members must have the community's "
                f"{n}-hour horizon"
            )
        by_id = {member.consumer_id: member for member in member_values}
        prepared.append((scenario, scenario_id, probability, by_id))

    if not np.isclose(sum(probabilities), 1.0, atol=1e-9, rtol=0):
        raise ValueError(
            f"Scenario probabilities must sum to one; got {sum(probabilities):.12g}"
        )

    day_ahead_prices = np.asarray(community.energy_price, dtype=float)
    capacity = np.asarray(community.contract.capacity_limit_kW, dtype=float)
    if day_ahead_prices.shape != (n,) or not np.all(np.isfinite(day_ahead_prices)):
        raise ValueError(f"Community day-ahead prices must contain {n} finite values")
    if capacity.shape != (n,) or not np.all(np.isfinite(capacity)) or np.any(capacity < 0):
        raise ValueError(f"Community capacity limit must contain {n} finite nonnegative values")

    reference = community.members[0]
    for member in community.members[1:]:
        if (
            not np.allclose(member.energy_price, reference.energy_price, rtol=0, atol=1e-12)
            or not np.isclose(member.import_tariff, reference.import_tariff, rtol=0, atol=1e-12)
            or not np.isclose(member.export_tariff, reference.export_tariff, rtol=0, atol=1e-12)
        ):
            raise ValueError("Community meter requires common prices and tariffs")
    beta = float(community.contract.tariff_discount_ratio)
    penalty_rate = float(community.contract.penalty_DKK_per_kWh)
    if not np.isfinite(beta) or not np.isfinite(penalty_rate):
        raise ValueError("Community tariff discount and penalty must be finite")

    component_names = (
        "energy_market_DKK",
        "grid_tariffs_DKK",
        "pv_production_DKK",
        "disutility_DKK",
        "congestion_penalty_DKK",
    )
    response_methods = ["independent"]
    if response_mode in {"optimistic", "both", "all"}:
        response_methods.append("optimistic")
    if response_mode in {"pessimistic", "all"}:
        response_methods.append("pessimistic")
    weighted_components = {
        method: dict.fromkeys(component_names, 0.0)
        for method in response_methods
    }
    expected_exceedance_kWh = dict.fromkeys(response_methods, 0.0)
    cap_violation_probability = dict.fromkeys(response_methods, 0.0)
    expected_community_objectives = dict.fromkeys(response_methods, 0.0)
    total_solver_runtime_seconds = {
        method: 0.0 for method in response_methods if method != "independent"
    }
    evaluated = []

    def build_community_metrics(results, metrics):
        aggregate_net = np.sum(
            [results[cid].net_exchange_kW for cid in community_ids],
            axis=0,
        )
        community_import = np.maximum(aggregate_net, 0.0)
        community_export = np.maximum(-aggregate_net, 0.0)
        exceedance = np.maximum(community_import - capacity, 0.0)
        energy_market = float(np.sum(day_ahead_prices * aggregate_net))
        grid_tariffs = float(
            (1.0 - beta)
            * np.sum(
                reference.import_tariff * community_import
                + reference.export_tariff * community_export
            )
        )
        pv_cost = float(sum(
            metrics[cid]["pv_production_cost_DKK"] for cid in community_ids
        ))
        disutility = float(sum(
            metrics[cid]["disutility_cost_DKK"] for cid in community_ids
        ))
        congestion_penalty = float(np.sum(exceedance) * penalty_rate)
        components = {
            "energy_market_DKK": energy_market,
            "grid_tariffs_DKK": grid_tariffs,
            "pv_production_DKK": pv_cost,
            "disutility_DKK": disutility,
            "congestion_penalty_DKK": congestion_penalty,
        }
        congested = bool(np.any(exceedance > tolerance))
        return {
            "community_net_exchange_kW": aggregate_net,
            "community_import_kW": community_import,
            "community_export_kW": community_export,
            "capacity_limit_kW": capacity.copy(),
            "capacity_exceedance_kW": exceedance,
            "peak_community_import_kW": float(np.max(community_import)),
            "maximum_capacity_exceedance_kW": float(np.max(exceedance)),
            "capacity_exceedance_kWh": float(np.sum(exceedance)),
            "congested_hours": int(np.count_nonzero(exceedance > tolerance)),
            "capacity_satisfied": not congested,
            "daily_import_kWh": float(np.sum(community_import)),
            "daily_export_kWh": float(np.sum(community_export)),
            "daily_net_import_kWh": float(np.sum(aggregate_net)),
            "objective_components_DKK": components,
            "total_objective_DKK": float(sum(components.values())),
        }

    for scenario_index, (scenario, scenario_id, probability, members_by_id) in enumerate(prepared):
        member_results = {}
        member_metrics = {}
        for cid in community_ids:
            member = members_by_id[cid]
            result = solve_fixed_price_member(
                member,
                prices,
                terminal_soc="cyclic",
                verbose=False,
            )
            member_results[cid] = result
            member_metrics[cid] = _fixed_price_member_metrics(
                member,
                result,
                prices,
                scenario_id,
                tolerance=tolerance,
                objective_tolerance=objective_tolerance,
            )

        independent_community = build_community_metrics(member_results, member_metrics)
        independent_record = {
            "member_results": member_results,
            "members": member_metrics,
            "community": independent_community,
        }
        responses = {"independent": independent_record}

        if len(response_methods) > 1:
            minimum_objectives = {
                cid: float(member_results[cid].objective_DKK)
                for cid in community_ids
            }
            scenario_community = replace(
                community, members=[members_by_id[cid] for cid in community_ids]
            )
            for method in ("optimistic", "pessimistic"):
                if method not in response_methods:
                    continue
                community_response = solve_fixed_price_community_response(
                    scenario_community,
                    prices,
                    minimum_objectives,
                    response_mode=method,
                    optimal_face_tolerance_DKK=optimal_face_tolerance_DKK,
                    terminal_soc="cyclic",
                    verbose=False,
                )
                response_members = {}
                for cid in community_ids:
                    result = community_response.member_results[cid]
                    response_members[cid] = _fixed_price_member_metrics(
                        members_by_id[cid],
                        result,
                        prices,
                        scenario_id,
                        tolerance=tolerance,
                        objective_tolerance=objective_tolerance,
                    )
                    objective_difference = (
                        result.objective_DKK - minimum_objectives[cid]
                    )
                    if (
                        objective_difference < -1e-6
                        or objective_difference
                        > optimal_face_tolerance_DKK + 1e-6
                    ):
                        raise ValueError(
                            f"Scenario {scenario_id}, consumer {cid}: {method} "
                            "objective differs from the independent optimum by "
                            f"{objective_difference:.9g} DKK"
                        )

                response_community = build_community_metrics(
                    community_response.member_results, response_members
                )
                solver_imports = np.asarray(
                    community_response.community_import_kW, dtype=float
                )
                solver_exports = np.asarray(
                    community_response.community_export_kW, dtype=float
                )
                solver_exceedance_values = np.asarray(
                    community_response.community_exceedance_kW, dtype=float
                )
                solver_energy_market = float(
                    np.sum(day_ahead_prices * (solver_imports - solver_exports))
                )
                solver_grid_tariffs = float(
                    (1.0 - beta)
                    * np.sum(
                        reference.import_tariff * solver_imports
                        + reference.export_tariff * solver_exports
                    )
                )
                solver_pv_production = float(
                    sum(
                        members_by_id[cid].pv_marginal_cost
                        * np.sum(community_response.member_results[cid].pv_kW)
                        for cid in community_ids
                    )
                )
                solver_disutility = float(
                    sum(
                        float(members_by_id[cid].linear_disutility)
                        * np.sum(
                            community_response.member_results[cid].deviation_kW
                        )
                        for cid in community_ids
                    )
                )
                solver_congestion_penalty = float(
                    penalty_rate * np.sum(solver_exceedance_values)
                )
                solver_components = {
                    "energy_market_DKK": solver_energy_market,
                    "grid_tariffs_DKK": solver_grid_tariffs,
                    "pv_production_DKK": solver_pv_production,
                    "disutility_DKK": solver_disutility,
                    "congestion_penalty_DKK": solver_congestion_penalty,
                }
                solver_feasibility_tolerance = (
                    community_response.solver_feasibility_tolerance
                )
                solver_integrality_tolerance = (
                    community_response.solver_integrality_tolerance
                )
                if (
                    solver_feasibility_tolerance is None
                    or solver_integrality_tolerance is None
                ):
                    raise RuntimeError(
                        f"{method.capitalize()} community response omitted "
                        "solver tolerances"
                    )
                maximum_metering_residual = 0.0
                maximum_import_residual = 0.0
                maximum_export_residual = 0.0
                maximum_exceedance_residual = 0.0
                for t in range(n):
                    solver_import = float(
                        community_response.community_import_kW[t]
                    )
                    reconstructed_import = float(
                        response_community["community_import_kW"][t]
                    )
                    import_difference = abs(
                        solver_import - reconstructed_import
                    )
                    solver_export = float(
                        community_response.community_export_kW[t]
                    )
                    reconstructed_export = float(
                        response_community["community_export_kW"][t]
                    )
                    export_difference = abs(
                        solver_export - reconstructed_export
                    )
                    solver_exceedance = float(
                        community_response.community_exceedance_kW[t]
                    )
                    reconstructed_exceedance = float(
                        response_community["capacity_exceedance_kW"][t]
                    )
                    exceedance_difference = abs(
                        solver_exceedance - reconstructed_exceedance
                    )
                    maximum_import_residual = max(
                        maximum_import_residual, import_difference
                    )
                    maximum_export_residual = max(
                        maximum_export_residual, export_difference
                    )
                    maximum_exceedance_residual = max(
                        maximum_exceedance_residual, exceedance_difference
                    )
                    maximum_metering_residual = max(
                        maximum_metering_residual,
                        import_difference,
                        export_difference,
                        exceedance_difference,
                    )
                    if max(
                        import_difference,
                        export_difference,
                        exceedance_difference,
                    ) > tolerance:
                        raise ValueError(
                            f"Scenario {scenario_id}, hour {t + 1}: {method} "
                            "community metering is inconsistent; "
                            f"aggregate consumer net exchange="
                            f"{response_community['community_net_exchange_kW'][t]:.17g} kW; "
                            f"feeder capacity={capacity[t]:.17g} kW; "
                            f"solver community import={solver_import:.17g} kW; "
                            f"reconstructed community import={reconstructed_import:.17g} kW; "
                            f"absolute import difference={import_difference:.17g} kW; "
                            f"solver community export={solver_export:.17g} kW; "
                            f"reconstructed community export={reconstructed_export:.17g} kW; "
                            f"absolute export difference={export_difference:.17g} kW; "
                            f"solver capacity exceedance={solver_exceedance:.17g} kW; "
                            f"reconstructed capacity exceedance="
                            f"{reconstructed_exceedance:.17g} kW; "
                            f"absolute exceedance difference="
                            f"{exceedance_difference:.17g} kW; "
                            f"validation tolerance={tolerance:.17g} kW; "
                            f"Gurobi FeasibilityTol="
                            f"{solver_feasibility_tolerance:.17g}; "
                            f"Gurobi IntFeasTol="
                            f"{solver_integrality_tolerance:.17g}"
                        )
                maximum_absolute_deviation_residual = max(
                    float(
                        np.max(
                            np.abs(
                                community_response.member_results[cid].deviation_kW
                                - np.abs(
                                    community_response.member_results[cid].load_kW
                                    - members_by_id[cid].reference_load
                                )
                            )
                        )
                    )
                    for cid in community_ids
                )
                if not np.isclose(
                    response_community["total_objective_DKK"],
                    community_response.objective_DKK,
                    atol=objective_tolerance,
                    rtol=0,
                ):
                    solver_objective = float(community_response.objective_DKK)
                    reconstructed_objective = float(
                        response_community["total_objective_DKK"]
                    )
                    absolute_difference = abs(
                        solver_objective - reconstructed_objective
                    )
                    objective_scale = max(
                        abs(solver_objective), abs(reconstructed_objective)
                    )
                    relative_difference = (
                        absolute_difference / objective_scale
                        if objective_scale > 0 else 0.0
                    )
                    component_details = "; ".join(
                        f"{name}: solver={solver_components[name]:.17g} DKK, "
                        f"reconstructed="
                        f"{response_community['objective_components_DKK'][name]:.17g} DKK, "
                        f"absolute difference="
                        f"{abs(solver_components[name] - response_community['objective_components_DKK'][name]):.17g} DKK"
                        for name in component_names
                    )
                    best_bound = community_response.best_bound_DKK
                    mip_gap = community_response.mip_gap
                    best_bound_text = (
                        f"{best_bound:.17g} DKK"
                        if best_bound is not None else "unavailable"
                    )
                    mip_gap_text = (
                        f"{mip_gap:.17g}"
                        if mip_gap is not None else "unavailable"
                    )
                    raise ValueError(
                        f"Pricing strategy/run={evaluation_context}; scenario "
                        f"index={scenario_index}, ID={scenario_id}; response={method}; "
                        f"solver objective={solver_objective:.17g} DKK; "
                        f"reconstructed objective={reconstructed_objective:.17g} DKK; "
                        f"absolute difference={absolute_difference:.17g} DKK; "
                        f"relative difference={relative_difference:.17g} "
                        "(absolute difference divided by the larger absolute objective); "
                        f"validation tolerance={objective_tolerance:.17g} DKK; "
                        f"cost components: {component_details}; "
                        f"maximum metering residual={maximum_metering_residual:.17g} kW "
                        f"(import={maximum_import_residual:.17g}, "
                        f"export={maximum_export_residual:.17g}, "
                        f"exceedance={maximum_exceedance_residual:.17g}); "
                        f"maximum absolute-deviation residual="
                        f"{maximum_absolute_deviation_residual:.17g} kW; "
                        f"Gurobi FeasibilityTol="
                        f"{solver_feasibility_tolerance:.17g}; "
                        f"Gurobi IntFeasTol="
                        f"{solver_integrality_tolerance:.17g}; "
                        f"solver status={community_response.solver_status}; "
                        f"objective bound={best_bound_text}; "
                        f"MIP gap={mip_gap_text}"
                    )
                if (
                    method == "optimistic"
                    and response_community["total_objective_DKK"]
                    > independent_community["total_objective_DKK"]
                    + objective_tolerance
                ):
                    raise ValueError(
                        f"Scenario {scenario_id}: optimistic community cost "
                        "exceeds the independent response cost"
                    )
                if (
                    method == "pessimistic"
                    and response_community["total_objective_DKK"]
                    < independent_community["total_objective_DKK"]
                    - objective_tolerance
                ):
                    raise ValueError(
                        f"Scenario {scenario_id}: pessimistic community cost "
                        "is below the independent response cost"
                    )
                response_record = {
                    "member_results": community_response.member_results,
                    "members": response_members,
                    "community": response_community,
                    "solver_objective_DKK": community_response.objective_DKK,
                    "solver_status": community_response.solver_status,
                    "runtime_seconds": community_response.runtime_seconds,
                    "best_objective_bound_DKK": community_response.best_bound_DKK,
                    "mip_gap": community_response.mip_gap,
                    "optimal_face_tolerance_DKK": optimal_face_tolerance_DKK,
                    "optimality_proven": (
                        community_response.solver_status == GRB.OPTIMAL
                    ),
                }
                response_record["manager_accounting"] = (
                    calculate_q3_manager_surplus(
                        {
                            "id": scenario_id,
                            "members": response_members,
                            "community": response_community,
                        },
                        tolerance=objective_tolerance,
                    )
                )
                responses[method] = response_record

        independent_record["manager_accounting"] = calculate_q3_manager_surplus(
            {
                "id": scenario_id,
                "members": member_metrics,
                "community": independent_community,
            },
            tolerance=objective_tolerance,
        )
        evaluated_scenario = {
            "id": scenario_id,
            "probability": probability,
            "theta": scenario.get("theta"),
            "member_results": member_results,
            "members": member_metrics,
            "community": independent_community,
            "responses": responses,
        }
        if "optimistic" in responses:
            evaluated_scenario["independent_minus_optimistic_cost_DKK"] = (
                independent_community["total_objective_DKK"]
                - responses["optimistic"]["community"]["total_objective_DKK"]
            )
        if "pessimistic" in responses:
            evaluated_scenario["pessimistic_minus_independent_cost_DKK"] = (
                responses["pessimistic"]["community"]["total_objective_DKK"]
                - independent_community["total_objective_DKK"]
            )
        if "optimistic" in responses and "pessimistic" in responses:
            tie_breaking_cost_range = (
                responses["pessimistic"]["community"]["total_objective_DKK"]
                - responses["optimistic"]["community"]["total_objective_DKK"]
            )
            evaluated_scenario["pessimistic_minus_optimistic_cost_DKK"] = (
                tie_breaking_cost_range
            )
            evaluated_scenario["tie_breaking_cost_range_DKK"] = (
                tie_breaking_cost_range
            )
        evaluated.append(evaluated_scenario)

        for method in response_methods:
            metrics = responses[method]["community"]
            expected_community_objectives[method] += (
                probability * metrics["total_objective_DKK"]
            )
            if method in total_solver_runtime_seconds:
                total_solver_runtime_seconds[method] += float(
                    responses[method]["runtime_seconds"]
                )
            for name, value in metrics["objective_components_DKK"].items():
                weighted_components[method][name] += probability * value
            expected_exceedance_kWh[method] += (
                probability * metrics["capacity_exceedance_kWh"]
            )
            if not metrics["capacity_satisfied"]:
                cap_violation_probability[method] += probability

    return {
        "prices_DKK_per_kWh": prices.copy(),
        "dt_hours": 1.0,
        "tolerance": tolerance,
        "objective_tolerance_DKK": objective_tolerance,
        "optimal_face_tolerance_DKK": optimal_face_tolerance_DKK,
        "response_mode": response_mode,
        "scenario_count": len(evaluated),
        "expected_objective_components_DKK": weighted_components["independent"],
        "expected_community_objective_DKK": expected_community_objectives["independent"],
        "expected_capacity_exceedance_kWh": expected_exceedance_kWh["independent"],
        "probability_of_capacity_exceedance": cap_violation_probability["independent"],
        "responses": {
            method: {
                "expected_objective_components_DKK": weighted_components[method],
                "expected_community_objective_DKK": expected_community_objectives[method],
                "expected_capacity_exceedance_kWh": expected_exceedance_kWh[method],
                "probability_of_capacity_exceedance": cap_violation_probability[method],
                "total_solver_runtime_seconds": (
                    total_solver_runtime_seconds[method]
                    if method in total_solver_runtime_seconds else None
                ),
            }
            for method in response_methods
        },
        "expected_independent_minus_optimistic_cost_DKK": (
            expected_community_objectives["independent"]
            - expected_community_objectives["optimistic"]
            if "optimistic" in response_methods else None
        ),
        "expected_pessimistic_minus_independent_cost_DKK": (
            expected_community_objectives["pessimistic"]
            - expected_community_objectives["independent"]
            if "pessimistic" in response_methods else None
        ),
        "expected_pessimistic_minus_optimistic_cost_DKK": (
            expected_community_objectives["pessimistic"]
            - expected_community_objectives["optimistic"]
            if {"pessimistic", "optimistic"} <= set(response_methods) else None
        ),
        "expected_tie_breaking_cost_range_DKK": (
            expected_community_objectives["pessimistic"]
            - expected_community_objectives["optimistic"]
            if {"pessimistic", "optimistic"} <= set(response_methods) else None
        ),
        "interpretation_note": (
            "The independent response uses the schedule selected by each "
            "separate consumer LP. The optimistic and pessimistic responses "
            "minimize and maximize community cost, respectively, over the "
            "consumers' independently optimal response sets."
        ),
        "scenarios": evaluated,
    }


# ==========================================================
# QUESTION 3: EXTENDED OUT-OF-SAMPLE EVALUATION
# ==========================================================

def q3_scenario_weights(rows):
    """Return one sample's weights keyed by the saved scenario IDs."""
    weights = {}
    for row in rows:
        scenario = row["scenario_id"]
        probability = float(row["probability"])
        if scenario in weights or not np.isfinite(probability) or probability <= 0:
            raise ValueError("Expected distinct scenario IDs and positive probabilities")
        weights[scenario] = probability
    if not np.isclose(sum(weights.values()), 1.0, rtol=0, atol=1e-9):
        raise ValueError("Q3 scenario weights must sum to one")
    return weights


def q3_mean_member_losses(rows, weights):
    """Compute each member's mean positive loss against its Model I option."""
    members = {}
    for row in rows:
        member = row["consumer_id"]
        scenario = row["scenario_id"]
        losses = members.setdefault(member, {})
        gain = float(row["gain_vs_I_DKK"])
        if scenario not in weights or scenario in losses or not np.isfinite(gain):
            raise ValueError(f"Invalid loss observation for {member} in scenario {scenario}")
        if not np.isclose(float(row["probability"]), weights[scenario], rtol=0, atol=1e-9):
            raise ValueError(f"Unexpected scenario weight for {member} in scenario {scenario}")
        losses[scenario] = max(0.0, -gain)
    if not members or any(losses.keys() != weights.keys() for losses in members.values()):
        raise ValueError("Every member must have a loss observation for every scenario")
    return {
        member: sum(weight * losses[scenario] for scenario, weight in weights.items())
        for member, losses in members.items()
    }


def calculate_q3_manager_surplus(scenario, *, tolerance=1e-5):
    """Reconcile a fixed-price scenario's manager and member costs in DKK."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Accounting tolerance must be finite and positive")
    members = scenario["members"]
    community = scenario["community"]
    components = community["objective_components_DKK"]
    payments = sum(m["internal_electricity_payment_DKK"] for m in members.values())
    individual_cost = sum(m["total_member_objective_DKK"] for m in members.values())
    external = sum(components[k] for k in (
        "energy_market_DKK", "grid_tariffs_DKK", "congestion_penalty_DKK"))
    surplus = payments - external
    residual = individual_cost - community["total_objective_DKK"] - surplus
    if not np.all(np.isfinite([payments, individual_cost, external, surplus, residual])):
        raise ValueError(f"Scenario {scenario['id']}: nonfinite accounting values")
    if abs(residual) > tolerance:
        raise ValueError(f"Scenario {scenario['id']}: manager accounting residual "
                         f"{residual:.9g} DKK exceeds {tolerance:g} DKK")
    return {"total_internal_payments_DKK": float(payments),
            "external_electricity_bill_DKK": float(external),
            "manager_surplus_DKK": float(surplus),
            "manager_deficit": bool(surplus < -tolerance),
            "total_individual_cost_DKK": float(individual_cost),
            "accounting_identity_residual_DKK": float(residual)}


def calculate_q3_reference_costs(community, scenarios):
    """Solve Model I with fixed nominal individual caps under realized preferences."""
    from dataclasses import replace
    from .model import solve_individual_contracts

    scenarios = list(scenarios)
    if not scenarios:
        raise ValueError("At least one scenario is required")
    probabilities = [float(s["probability"]) for s in scenarios]
    if (not np.all(np.isfinite(probabilities)) or any(p < 0 for p in probabilities)
            or not np.isclose(sum(probabilities), 1.0, atol=1e-9, rtol=0)):
        raise ValueError("Scenario probabilities must be nonnegative and sum to one")
    expected_ids = set(community.member_ids)
    costs = {}
    for scenario in scenarios:
        sid = scenario["id"]
        if sid in costs:
            raise ValueError(f"Duplicate scenario ID {sid!r}")
        members = scenario["members"]
        members = list(members.values()) if isinstance(members, Mapping) else list(members)
        ids = [member.consumer_id for member in members]
        if len(ids) != len(set(ids)) or set(ids) != expected_ids:
            raise ValueError(f"Scenario {sid}: members do not match the community")
        result = solve_individual_contracts(replace(community, members=members))
        if set(result) != expected_ids:
            raise ValueError(f"Scenario {sid}: Model I returned mismatched members")
        costs[sid] = {cid: float(result[cid].objective_DKK) for cid in ids}
        if not np.all(np.isfinite(list(costs[sid].values()))):
            raise ValueError(f"Scenario {sid}: Model I returned a nonfinite cost")
    return costs
