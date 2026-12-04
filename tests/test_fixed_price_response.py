import json
from dataclasses import replace
import io
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pytest
from gurobipy import GRB

import main as main_module
from main import prepare_q3_scenarios
from src.analysis import evaluate_fixed_prices_under_uncertainty
from src.data_loader import load_community
from src.model import (
    ReferenceResult,
    _require_fixed_price_response_optimal,
    solve_fixed_price_community_response,
)


def _dp_prices():
    result_path = Path(__file__).with_name("fixtures") / "d1_c_supported_prices.json"
    with result_path.open(encoding="utf-8") as f:
        dp_results = json.load(f)
    hourly = sorted(dp_results["hourly"], key=lambda row: row["hour"])
    return np.array(
        [row["dp_internal_price_DKK_per_kWh"] for row in hourly],
        dtype=float,
    ), dp_results


def test_fixed_price_response_matches_dp():
    community = load_community("base")
    prices, dp_results = _dp_prices()
    scenarios = prepare_q3_scenarios(community, n=1, seed=1)

    evaluation = evaluate_fixed_prices_under_uncertainty(
        community,
        prices,
        scenarios,
        response_mode="both",
    )

    assert len(prices) == 24
    assert len(community.members) == 16
    assert evaluation["scenario_count"] == 1
    result_scenario = evaluation["scenarios"][0]
    optimistic = result_scenario["responses"]["optimistic"]
    dp_members = {
        row["consumer_id"]: row
        for row in dp_results["members"]
    }

    for member in community.members:
        result = result_scenario["member_results"][member.consumer_id]
        expected_cost = dp_members[member.consumer_id]["settled_cost_DP_DKK"]
        np.testing.assert_allclose(
            result.objective_DKK,
            expected_cost,
            atol=1e-5,
            rtol=0,
            err_msg=f"Mismatch for {member.consumer_id}",
        )
        assert (
            result_scenario["members"][member.consumer_id][
                "maximum_constraint_violation"
            ]
            <= 1e-6
        )
        np.testing.assert_allclose(
            optimistic["members"][member.consumer_id]["total_member_objective_DKK"],
            expected_cost,
            atol=2e-5,
            rtol=0,
        )
    np.testing.assert_allclose(
        optimistic["community"]["total_objective_DKK"],
        dp_results["summary"]["objectives_DKK"]["DP"],
        atol=1e-4,
        rtol=0,
    )
    assert (
        optimistic["community"]["total_objective_DKK"]
        <= result_scenario["community"]["total_objective_DKK"] + 1e-5
    )
    assert abs(
        optimistic["manager_accounting"]["accounting_identity_residual_DKK"]
    ) <= 1e-5


def _indifference_case():
    base = load_community("base")
    template = next(
        member for member in base.members
        if not member.has_pv and not member.has_battery
    )
    members = [
        replace(
            template,
            consumer_id=cid,
            hours=np.arange(2),
            energy_price=np.zeros(2),
            pv_profile=np.zeros(2),
            pv_available=np.zeros(2),
            reference_load=np.ones(2),
            load_lower_kWh=np.zeros(2),
            load_upper_kWh=np.full(2, 2.0),
            min_daily_energy_kWh=2.0,
            linear_disutility=0.25,
            max_import_kW=2.0,
            max_export_kW=2.0,
        )
        for cid in ("A", "B")
    ]
    contract = replace(
        base.contract,
        capacity_limit_kW=np.full(2, 2.0),
        penalty_DKK_per_kWh=1000.0,
    )
    return replace(base, members=members, contract=contract)


def _congested_tied_response(member, _prices, **_kwargs):
    load = np.array([2.0, 0.0])
    return ReferenceResult(
        consumer_id=member.consumer_id,
        objective_DKK=0.0,
        load_kW=load,
        pv_kW=np.zeros(2),
        import_kW=load.copy(),
        export_kW=np.zeros(2),
        net_exchange_kW=load.copy(),
        deviation_kW=np.ones(2),
        soc_kWh=None,
        charge_kW=None,
        discharge_kW=None,
    )


def test_optimistic_response_resolves_indifference_for_community_cost():
    community = _indifference_case()
    scenario = {
        "id": 0,
        "probability": 1.0,
        "members": community.members,
    }
    with patch(
        "src.analysis.solve_fixed_price_member",
        side_effect=_congested_tied_response,
    ) as independent_solver:
        evaluation = evaluate_fixed_prices_under_uncertainty(
            community,
            np.array([-0.25, 0.25]),
            [scenario],
            response_mode="both",
        )

    assert independent_solver.call_count == len(community.members)
    result = evaluation["scenarios"][0]
    independent = result["responses"]["independent"]
    optimistic = result["responses"]["optimistic"]
    assert independent["community"]["capacity_exceedance_kWh"] == pytest.approx(2.0)
    assert optimistic["community"]["capacity_exceedance_kWh"] == pytest.approx(0.0)
    assert optimistic["community"]["total_objective_DKK"] < (
        independent["community"]["total_objective_DKK"]
    )
    assert result["independent_minus_optimistic_cost_DKK"] > 0
    for cid in community.member_ids:
        assert optimistic["members"][cid]["total_member_objective_DKK"] == pytest.approx(
            independent["members"][cid]["total_member_objective_DKK"],
            abs=1e-6,
        )
        assert optimistic["members"][cid]["maximum_constraint_violation"] <= 1e-6
    np.testing.assert_allclose(
        optimistic["community"]["community_import_kW"],
        np.maximum(optimistic["community"]["community_net_exchange_kW"], 0),
    )
    np.testing.assert_allclose(
        optimistic["community"]["community_export_kW"],
        np.maximum(-optimistic["community"]["community_net_exchange_kW"], 0),
    )
    np.testing.assert_allclose(
        optimistic["community"]["capacity_exceedance_kW"],
        np.maximum(
            optimistic["community"]["community_import_kW"]
            - optimistic["community"]["capacity_limit_kW"],
            0,
        ),
    )
    assert abs(
        optimistic["manager_accounting"]["accounting_identity_residual_DKK"]
    ) <= 1e-5


def test_pessimistic_response_selects_highest_community_cost_on_optimal_faces():
    community = _indifference_case()
    scenario = {
        "id": 0,
        "probability": 1.0,
        "members": community.members,
    }
    with patch(
        "src.analysis.solve_fixed_price_member",
        side_effect=_congested_tied_response,
    ) as independent_solver:
        evaluation = evaluate_fixed_prices_under_uncertainty(
            community,
            np.array([-0.25, 0.25]),
            [scenario],
            response_mode="all",
        )

    assert independent_solver.call_count == len(community.members)
    result = evaluation["scenarios"][0]
    independent = result["responses"]["independent"]
    optimistic = result["responses"]["optimistic"]
    pessimistic = result["responses"]["pessimistic"]
    assert pessimistic["optimality_proven"] is True
    assert pessimistic["community"]["capacity_exceedance_kWh"] == pytest.approx(2.0)
    assert pessimistic["community"]["total_objective_DKK"] >= (
        independent["community"]["total_objective_DKK"] - 1e-5
    )
    assert pessimistic["community"]["total_objective_DKK"] >= (
        optimistic["community"]["total_objective_DKK"] - 1e-5
    )
    assert result["pessimistic_minus_independent_cost_DKK"] == pytest.approx(
        pessimistic["community"]["total_objective_DKK"]
        - independent["community"]["total_objective_DKK"]
    )
    assert result["pessimistic_minus_optimistic_cost_DKK"] == pytest.approx(
        pessimistic["community"]["total_objective_DKK"]
        - optimistic["community"]["total_objective_DKK"]
    )
    assert result["tie_breaking_cost_range_DKK"] == pytest.approx(
        result["pessimistic_minus_optimistic_cost_DKK"]
    )
    assert evaluation["expected_pessimistic_minus_independent_cost_DKK"] == pytest.approx(
        result["pessimistic_minus_independent_cost_DKK"]
    )
    assert evaluation["expected_pessimistic_minus_optimistic_cost_DKK"] == pytest.approx(
        result["pessimistic_minus_optimistic_cost_DKK"]
    )
    assert evaluation["expected_tie_breaking_cost_range_DKK"] == pytest.approx(
        result["tie_breaking_cost_range_DKK"]
    )

    for cid in community.member_ids:
        member = next(member for member in community.members if member.consumer_id == cid)
        schedule = pessimistic["member_results"][cid]
        metrics = pessimistic["members"][cid]
        individual_optimum = independent["members"][cid][
            "total_member_objective_DKK"
        ]
        assert schedule.objective_DKK >= individual_optimum - 1e-5
        assert schedule.objective_DKK <= individual_optimum + 1e-6 + 1e-5
        np.testing.assert_allclose(
            schedule.load_kW, np.array([2.0, 0.0]), atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            schedule.deviation_kW,
            np.abs(schedule.load_kW - member.reference_load),
            atol=1e-6,
            rtol=0,
        )
        assert metrics["maximum_constraint_violation"] <= 1e-6

    community_metrics = pessimistic["community"]
    np.testing.assert_allclose(
        community_metrics["community_import_kW"],
        np.maximum(community_metrics["community_net_exchange_kW"], 0),
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        community_metrics["community_export_kW"],
        np.maximum(-community_metrics["community_net_exchange_kW"], 0),
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        community_metrics["capacity_exceedance_kW"],
        np.maximum(
            community_metrics["community_import_kW"]
            - community_metrics["capacity_limit_kW"],
            0,
        ),
        atol=1e-6,
        rtol=0,
    )
    assert community_metrics["total_objective_DKK"] == pytest.approx(
        pessimistic["solver_objective_DKK"], abs=1e-5
    )
    assert abs(
        pessimistic["manager_accounting"]["accounting_identity_residual_DKK"]
    ) <= 1e-5


def test_pessimistic_objective_mismatch_reports_components_and_context():
    community = _indifference_case()
    scenario = {
        "id": 10,
        "probability": 1.0,
        "members": community.members,
    }
    original_solver = solve_fixed_price_community_response

    def offset_solver(*args, **kwargs):
        result = original_solver(*args, **kwargs)
        return replace(result, objective_DKK=result.objective_DKK + 0.01)

    with patch(
        "src.analysis.solve_fixed_price_member",
        side_effect=_congested_tied_response,
    ), patch(
        "src.analysis.solve_fixed_price_community_response",
        side_effect=offset_solver,
    ):
        with pytest.raises(ValueError, match="response=pessimistic") as exc_info:
            evaluate_fixed_prices_under_uncertainty(
                community,
                np.array([-0.25, 0.25]),
                [scenario],
                response_mode="pessimistic",
                evaluation_context="StochasticRunA",
            )

    message = str(exc_info.value)
    for detail in (
        "Pricing strategy/run=StochasticRunA",
        "scenario index=0, ID=10",
        "solver objective=",
        "reconstructed objective=",
        "relative difference=",
        "validation tolerance=",
        "energy_market_DKK",
        "grid_tariffs_DKK",
        "pv_production_DKK",
        "disutility_DKK",
        "congestion_penalty_DKK",
        "maximum metering residual=",
        "maximum absolute-deviation residual=",
        "Gurobi FeasibilityTol=",
        "Gurobi IntFeasTol=",
        "solver status=",
        "objective bound=",
        "MIP gap=",
    ):
        assert detail in message


def test_community_response_rejects_infeasible_optimal_faces():
    community = _indifference_case()
    for mode in ("optimistic", "pessimistic"):
        with pytest.raises(RuntimeError, match="did not reach proven optimality"):
            solve_fixed_price_community_response(
                community,
                np.array([-0.25, 0.25]),
                {"A": -1e9, "B": -1e9},
                response_mode=mode,
            )


def test_unproven_fixed_price_response_never_reports_incumbent_as_optimal():
    incumbent_model = SimpleNamespace(
        Status=GRB.TIME_LIMIT,
        SolCount=1,
        ObjVal=10.0,
        ObjBound=12.5,
        MIPGap=0.2,
        Runtime=30.0,
    )
    with pytest.raises(
        RuntimeError,
        match="feasible incumbent is not proven optimal",
    ) as exc_info:
        _require_fixed_price_response_optimal(incumbent_model, "pessimistic")
    assert "incumbent objective=10 DKK" in str(exc_info.value)
    assert "best bound=12.5 DKK" in str(exc_info.value)

    unsuccessful_model = SimpleNamespace(
        Status=GRB.INFEASIBLE,
        SolCount=0,
        Runtime=0.5,
    )
    with pytest.raises(RuntimeError, match="no feasible incumbent"):
        _require_fixed_price_response_optimal(unsuccessful_model, "pessimistic")


def test_q3_response_mode_cli_routes_saved_price_evaluations():
    with patch.object(main_module, "run_q3_fixed_price_evaluation") as evaluate, \
         patch("sys.argv", [
             "main.py", "--q3-evaluate", "--q3-response-mode", "both",
             "--q3-scenario-count", "5", "--q3-seed", "1",
         ]), redirect_stdout(io.StringIO()):
        main_module.main()
    assert evaluate.call_args.kwargs["response_mode"] == "both"
    assert evaluate.call_args.kwargs["n"] == 5
    assert evaluate.call_args.kwargs["seed"] == 1

    with patch.object(main_module, "run_q3_postprocessing") as postprocess, \
         patch("sys.argv", [
             "main.py", "--q3-postprocess", "--q3-response-mode", "optimistic",
         ]), redirect_stdout(io.StringIO()):
        main_module.main()
    assert postprocess.call_args.kwargs["response_mode"] == "optimistic"

    with patch.object(main_module, "run_q3_fixed_price_evaluation") as evaluate, \
         patch("sys.argv", [
             "main.py", "--q3-evaluate", "--q3-response-mode", "pessimistic",
             "--q3-price-file", "saved-prices.json",
         ]), redirect_stdout(io.StringIO()):
        main_module.main()
    assert evaluate.call_args.kwargs["response_mode"] == "pessimistic"
    assert evaluate.call_args.kwargs["price_file"] == Path("saved-prices.json")

    with patch.object(main_module, "run_q3_postprocessing") as postprocess, \
         patch("sys.argv", [
             "main.py", "--q3-postprocess", "--q3-response-mode", "all",
         ]), redirect_stdout(io.StringIO()):
        main_module.main()
    assert postprocess.call_args.kwargs["response_mode"] == "all"


def test_q3_scenarios_use_selected_day_and_preserve_community():
    community = load_community("base", day="d3")
    original_profiles = {
        member.consumer_id: member.reference_load.copy()
        for member in community.members
    }
    original_minimums = {
        member.consumer_id: member.min_daily_energy_kWh
        for member in community.members
    }

    for count in (1, 5, 10, 100):
        scenarios = prepare_q3_scenarios(community, n=count, seed=1)
        assert len(scenarios) == count
        assert np.isclose(sum(s["probability"] for s in scenarios), 1.0)
        for scenario in scenarios:
            assert len(scenario["members"]) == 16
            assert set(scenario["theta"]["profile"]) == set(community.member_ids)
            assert all(member.n_hours == 24 for member in scenario["members"])

    baseline = prepare_q3_scenarios(community, n=1, seed=1)[0]
    assert all(value == 1.0 for value in baseline["theta"]["profile"].values())
    for member in baseline["members"]:
        np.testing.assert_allclose(
            member.reference_load,
            original_profiles[member.consumer_id],
            atol=1e-12,
            rtol=0,
        )
        assert member.min_daily_energy_kWh == pytest.approx(
            original_minimums[member.consumer_id]
        )
    for member in community.members:
        np.testing.assert_allclose(
            member.reference_load,
            original_profiles[member.consumer_id],
            atol=0,
            rtol=0,
        )


def test_fixed_price_evaluation_rejects_invalid_inputs():
    community = load_community("base")
    prices, _ = _dp_prices()
    scenarios = prepare_q3_scenarios(community, n=1, seed=1)

    with pytest.raises(ValueError, match="exactly 24"):
        evaluate_fixed_prices_under_uncertainty(community, prices[:-1], scenarios)

    bad_probability = [dict(scenarios[0], probability=0.5)]
    with pytest.raises(ValueError, match="sum to one"):
        evaluate_fixed_prices_under_uncertainty(community, prices, bad_probability)

    with pytest.raises(ValueError, match="At least one scenario"):
        evaluate_fixed_prices_under_uncertainty(community, prices, [])

    with pytest.raises(ValueError, match="response_mode"):
        evaluate_fixed_prices_under_uncertainty(
            community, prices, scenarios, response_mode="invalid"
        )

    with pytest.raises(ValueError, match="Optimal-face tolerance"):
        evaluate_fixed_prices_under_uncertainty(
            community, prices, scenarios, optimal_face_tolerance_DKK=-1
        )
