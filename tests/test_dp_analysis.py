"""Analytical DP accounting, workflow and small MILP accounting checks."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import gurobipy as gp
from gurobipy import GRB

import main
from src.analysis import analyse_dp, export_dp_analysis, q3_mean_member_losses, q3_scenario_weights
from src.data_loader import load_community
from src.model import CommunityModel, CommunityResult, ReferenceResult, get_model_configuration
from src.plotting import plot_feeder_import


def analytical_case():
    """Two hours: import above the cap, then export; unequal C/DP prices."""
    members = [SimpleNamespace(
        consumer_id=cid, n_hours=2, reference_load=np.array(load),
        pv_marginal_cost=0.1, linear_disutility=0.25, slope_class=1,
        has_pv=has_pv, has_battery=False, archetype='L1+PV' if has_pv else 'L1',
    ) for cid, load, has_pv in (('buyer', [2.0, 0.5], False), ('supplier', [0.0, 0.0], True))]
    community = SimpleNamespace(
        community='test', day='d1', members=members, member_ids=['buyer', 'supplier'],
        energy_price=np.array([1.0, 2.0]), import_tariff=0.4, export_tariff=0.2,
        contract=SimpleNamespace(tariff_discount_ratio=0.5, penalty_DKK_per_kWh=3.0,
                                 capacity_limit_kW=np.ones(2)), summary=lambda: 'Test community')
    dp_prices = np.array([4.0, 2.1])
    own = {}
    for member in members:
        pv = np.array([0.0, 1.5]) if member.has_pv else np.zeros(2)
        net = member.reference_load - pv
        own[member.consumer_id] = ReferenceResult(
            consumer_id=member.consumer_id,
            objective_DKK=float(dp_prices @ net + member.pv_marginal_cost * pv.sum()),
            load_kW=member.reference_load.copy(), pv_kW=pv,
            import_kW=np.maximum(net, 0), export_kW=np.maximum(-net, 0),
            net_exchange_kW=net, deviation_kW=np.zeros(2),
            soc_kWh=None, charge_kW=None, discharge_kW=None)
    dp = CommunityResult(
        model_type='DP', objective_DKK=3.65, member_results=own,
        community_import_kW=np.array([2.0, 0.0]), community_export_kW=np.array([0.0, 1.0]),
        community_exceedance_kW=np.array([1.0, 0.0]), balance_duals=None,
        internal_prices=dp_prices, mip_gap=0.0, solver_status=GRB.OPTIMAL)
    centralized = copy.deepcopy(dp)
    centralized.model_type = 'C'
    centralized.balance_duals = np.array([4.2, 1.9])
    centralized.internal_prices = None
    centralized.mip_gap = None
    for result in centralized.member_results.values():
        result.objective_DKK = float('nan')  # C's unassigned member bills are normal.
    reference, individual = copy.deepcopy(own), copy.deepcopy(own)
    reference['buyer'].objective_DKK, reference['supplier'].objective_DKK = 10.0, -3.0
    individual['buyer'].objective_DKK, individual['supplier'].objective_DKK = 8.0, -3.2
    return community, reference, individual, centralized, dp


class DPAnalysisTests(unittest.TestCase):
    def test_member_loss_averages_include_days_without_loss(self):
        rows = [
            {'scenario_id': 'a', 'probability': .25, 'consumer_id': 'C1', 'gain_vs_I_DKK': -8},
            {'scenario_id': 'b', 'probability': .75, 'consumer_id': 'C1', 'gain_vs_I_DKK': 3},
        ]
        weights = q3_scenario_weights(rows)
        self.assertEqual(q3_mean_member_losses(rows, weights), {'C1': 2.0})
        with self.assertRaisesRegex(ValueError, 'every scenario'):
            q3_mean_member_losses(rows[:1], weights)

    def test_nominal_q3_matches_q2_soft_model_i(self):
        community = copy.deepcopy(load_community('base'))
        community.members = community.members[:1]
        cid = community.member_ids[0]
        community.contract.individual_capacity_limit_kW = {cid: community.contract.capacity_limit_kW.copy()}
        outside = main.solve_individual_contracts(community)
        q2 = CommunityModel(community, model_type='DP', budget_balance=True, reduce_kkt=True).build()
        try:
            model = q2.model
            model.update()
            slack = model.addVar(lb=0)
            model.addConstr(q2.follower_dual_objectives[cid] <= outside[cid].objective_DKK + slack)
            q2_phases = main.solve_ir_priorities(model, {cid: slack}, model.getObjective(), 15)
            q2_cost = model.ObjVal
        finally:
            q2.model.dispose()
        scenarios = main.prepare_q3_scenarios(community, n=1, seed=1)
        references = main.calculate_q3_reference_costs(community, scenarios)
        q3 = main.StochasticPricingModel(
            community, scenarios, expected_budget_balance=True, reference_costs_DKK=references,
            soft_ir='expected', time_limit=15, reduce_kkt=True,
        ).build()
        try:
            result = q3.solve()
            self.assertTrue(result['priority_results']['minimum_shortfall_certified'])
            self.assertTrue(q2_phases['minimum_shortfall_certified'])
            self.assertAlmostEqual(result['expected_cost_DKK'], q2_cost, places=5)
            self.assertAlmostEqual(result['expected_manager_surplus_DKK'], 0, places=5)
            self.assertAlmostEqual(result['priority_results']['shortfall']['incumbent_DKK'],
                                   q2_phases['shortfall']['incumbent_DKK'], places=5)
        finally:
            q3.model.dispose()

    def test_report_loader_rejects_stale_case_outside_the_study_ledger(self):
        from src.analysis import load_dp_report_data
        community,reference,individual,central,dp=analytical_case()
        community.contract.capacity_limit_daily_energy_factor=1.3
        a=analyse_dp(community,reference,individual,central,dp)
        payload=dict(summary=a.summary,members=a.members,hourly=a.hourly)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);point=root/'DP/cap_study/f_1.3';point.mkdir(parents=True)
            for filename in ['cap_only.json','budget_balance.json']:
                (point/filename).write_text(json.dumps(payload))
            (point.parent/'study.json').write_text(json.dumps(dict(rows=[
                dict(variant='cap_only',cap_factor=1.3,community_cost_DKK=dp.objective_DKK+1)])))
            with self.assertRaisesRegex(ValueError,'ledger'):
                load_dp_report_data(community,root)

    def test_report_plots_cli_does_not_solve(self):
        with patch.object(main,'run_q2_report_plots') as report, \
             patch.object(main,'solve_community') as solve, \
             patch('sys.argv',['main.py','--day','d1','--report-plots']), redirect_stdout(io.StringIO()):
            main.main()
        report.assert_called_once();solve.assert_not_called()
        with patch('sys.argv',['main.py','--report-plots','--sensitivity','cap']), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):main.main()

    def test_soft_checkpoint_reconstruction_checks_bills_and_bound_meaning(self):
        from src.analysis import soft_ir_report_payload
        community=copy.deepcopy(load_community('base'))
        member=community.members[0];community.members=[member]
        for key in ('energy_price','pv_profile','pv_available','reference_load','load_lower_kWh','load_upper_kWh'):
            setattr(member,key,getattr(member,key)[[10,16]].copy())
        member.hours=np.arange(2);member.min_daily_energy_kWh=float(member.reference_load.sum())
        community.contract.capacity_limit_kW=np.full(2,9.39)
        buy=member.energy_price+.25*member.import_tariff
        sell=member.energy_price-.25*member.export_tariff
        cost=float(buy@member.reference_load);ref=cost+.75*member.import_tariff*member.reference_load.sum()
        values={}
        for t in range(2):
            for name,value in {'internal_price':buy[t],'community_import':member.reference_load[t],
                               'community_export':0.,'community_exceedance':0.,
                               'C1_load':member.reference_load[t],'C1_pv':0.,'C1_deviation':0.}.items():
                values[f'{name}[{t}]']=value
        base=dict(summary=dict(objectives_DKK={'R':ref,'I':cost,'C':cost,'DP':cost}),
                  members=[dict(consumer_id='C1',reference_cost_DKK=ref,individual_cost_DKK=cost)],
                  hourly=[dict(hour=t+1,cap_kW=9.39,day_ahead_price_DKK_per_kWh=member.energy_price[t],
                               discounted_import_price_DKK_per_kWh=buy[t],discounted_export_price_DKK_per_kWh=sell[t]) for t in range(2)])
        diagnosis=dict(validation_passed=True,actual_community_cost_DKK=cost,solver_status_name='TIME_LIMIT',
                       best_bound_DKK=0.,best_total_ir_slack_DKK=0.,mip_gap=1.,
                       members=[dict(consumer_id='C1',settled_cost_DKK=cost,reference_cost_DKK=ref)])
        result=soft_ir_report_payload(community,base,diagnosis,values)
        self.assertAlmostEqual(result['summary']['manager_surplus_DKK'],0.)
        self.assertIsNone(result['summary']['best_bound_DKK'])
        self.assertEqual(result['summary']['IR_slack_lower_bound_DKK'],0.)
        self.assertFalse(result['summary']['dp_proven_optimal'])
        bad=copy.deepcopy(diagnosis);bad['actual_community_cost_DKK']+=1
        with self.assertRaises(ValueError):soft_ir_report_payload(community,base,bad,values)
        bad_values=dict(values);bad_values['community_exceedance[0]']=.1
        with self.assertRaises(ValueError):soft_ir_report_payload(community,base,diagnosis,bad_values)

    def test_q2_cap_study_cli_and_validation(self):
        with patch.object(main, 'run_dp_contract_sensitivity') as run, \
             patch('sys.argv', ['main.py','--model','DP','--sensitivity','cap',
                                '--cap-factors','1','6','--dp-time-limit','60']), redirect_stdout(io.StringIO()):
            main.main()
        self.assertEqual(run.call_args.kwargs['cap_factors'], [1.,6.])
        self.assertEqual(run.call_args.kwargs['time_limit'],60)
        for extra in (['--sensitivity','discount'], ['--sensitivity','cap','--budget-balance'],
                      ['--sensitivity','cap','--dp-time-limit','nan']):
            with patch('sys.argv',['main.py','--model','DP',*extra]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):main.main()

    def test_c_witness_preserves_dispatch_but_reconstructs_bills(self):
        community, _, _, central, _ = analytical_case()
        witness = main.central_price_witness(community, central)
        self.assertIsNone(witness.solver_status)  # Certificate, not a fabricated MILP run.
        self.assertIsNone(central.internal_prices)
        for member in community.members:
            own = witness.member_results[member.consumer_id]
            np.testing.assert_equal(own.net_exchange_kW, central.member_results[member.consumer_id].net_exchange_kW)
            expected = central.balance_duals@own.net_exchange_kW + member.pv_marginal_cost*own.pv_kW.sum()
            self.assertAlmostEqual(own.objective_DKK,expected)

    def test_response_ranges_distinguish_ties_from_epsilon_movement(self):
        from src.model import follower_exchange_ranges
        member = copy.deepcopy(load_community('base').members[0])
        indices = [10,16]
        for key in ('energy_price','pv_profile','pv_available','reference_load','load_lower_kWh','load_upper_kWh'):
            setattr(member,key,getattr(member,key)[indices].copy())
        member.hours = np.arange(2)
        member.min_daily_energy_kWh = float(member.reference_load.sum())
        tied = follower_exchange_ranges(member,[1.,1.5])
        unique = follower_exchange_ranges(member,[1.,1.])
        self.assertTrue(all(r['indifferent'] for r in tied))
        self.assertGreater(tied[0]['range_kW'], .5)
        self.assertFalse(any(r['indifferent'] for r in unique))
        with self.assertRaises(ValueError):follower_exchange_ranges(member,[1.,float('nan')])

    def setUp(self):
        self.case = analytical_case()

    def temporary_output(self):
        parent = Path(__file__).resolve().parents[1] / 'results'
        parent.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(prefix='dp_test_', dir=parent)
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_transfers_budget_and_participation(self):
        result = analyse_dp(*self.case)
        s = result.summary
        self.assertAlmostEqual(s['external_bill_DKK'], 3.5)
        self.assertAlmostEqual(s['total_payments_DKK'], 5.9)
        self.assertAlmostEqual(s['manager_surplus_DKK'], 2.4)
        self.assertFalse(s['manager_budget_balanced'])
        self.assertAlmostEqual(s['accounting_identity_residual_DKK'], 0)
        self.assertTrue(s['objectives_equal_within_tolerance'])
        self.assertAlmostEqual(s['max_absolute_price_difference_DKK_per_kWh'], 0.2)
        self.assertEqual(s['worse_off_vs_R'], [])
        self.assertEqual(s['worse_off_vs_I'], ['buyer', 'supplier'])
        self.assertAlmostEqual(result.members[1]['settled_cost_DP_DKK'], -3.0)
        self.assertAlmostEqual(result.costs['DP']['total_objective_DKK'], 3.65)
        # Arbitrary DP prices need not produce C's cap rent (3 DKK here).
        self.assertNotAlmostEqual(s['manager_surplus_DKK'], 3.0)

    def test_nonoptimal_status_and_unavailable_gap(self):
        self.case[-1].solver_status = GRB.TIME_LIMIT
        self.case[-1].mip_gap = float('inf')
        result = analyse_dp(*self.case)
        self.assertFalse(result.summary['dp_proven_optimal'])
        self.assertEqual(result.summary['solver_status_name'], 'TIME_LIMIT')
        self.assertIsNone(result.summary['mip_gap'])
        export_dp_analysis(result, self.temporary_output())

    def test_failed_validation_raises(self):
        mutations = [
            lambda dp: setattr(dp, 'community_import_kW', np.array([-1.0, 0.0])),
            lambda dp: setattr(dp, 'community_import_kW', np.array([2.1, 0.0])),
            lambda dp: setattr(dp, 'community_exceedance_kW', np.zeros(2)),
            lambda dp: setattr(dp, 'objective_DKK', 4.0),
            lambda dp: setattr(dp, 'objective_DKK', 3.0),
            lambda dp: setattr(dp.member_results['buyer'], 'objective_DKK', 100.0),
            lambda dp: setattr(dp, 'internal_prices', np.array([np.nan, 2.1])),
            lambda dp: setattr(dp, 'internal_prices', None),
        ]
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                case = copy.deepcopy(self.case)
                mutate(case[-1])
                with self.assertRaises(ValueError):
                    analyse_dp(*case)

    def test_export_rows_and_strict_json(self):
        result = analyse_dp(*self.case)
        folder = self.temporary_output()
        export_dp_analysis(result, folder)
        payload = json.loads((folder / 'cap_only.json').read_text(),
                             parse_constant=lambda value: self.fail(f'Nonfinite JSON: {value}'))
        self.assertEqual(set(payload), {'summary', 'hourly', 'members'})
        self.assertTrue(payload['summary']['validation_passed'])
        self.assertEqual(payload['summary']['cost_breakdown'], result.costs)
        self.assertEqual(payload['hourly'], result.hourly)
        self.assertEqual(payload['members'], result.members)
        self.assertEqual([path.name for path in folder.iterdir()], ['cap_only.json'])

    def test_shared_meter_plot_does_not_sum_member_imports(self):
        community, reference, _, centralized, dp = self.case
        try:
            with patch('matplotlib.figure.Figure.savefig'), patch('matplotlib.pyplot.close'):
                plot_feeder_import(community, {'R': reference, 'C': centralized, 'DP': dp}, self.temporary_output())
                lines = plt.gcf().axes[0].lines
                np.testing.assert_allclose(lines[0].get_ydata(), [2.0, 0.5])
                np.testing.assert_allclose(lines[1].get_ydata(), [2.0, 0.0])
                np.testing.assert_allclose(lines[2].get_ydata(), [2.0, 0.0])
        finally:
            plt.close('all')

    def test_runner_solves_each_model_once(self):
        community, reference, individual, centralized, dp = self.case
        results = {'R': reference, 'I': individual, 'C': centralized, 'DP': dp}
        folder = self.temporary_output()
        with patch('main.solve_community', side_effect=lambda c, model_type, verbose, **kwargs: results[model_type]) as solver, \
             patch('main.plot_feeder_import') as plot, redirect_stdout(io.StringIO()):
            main.run_dp_cap_only(community, folder, verbose=True)
        self.assertEqual([call.kwargs['model_type'] for call in solver.call_args_list], ['R', 'I', 'C', 'DP'])
        self.assertTrue(all(call.kwargs['verbose'] for call in solver.call_args_list))
        plot.assert_not_called()
        self.assertEqual([path.name for path in folder.iterdir()], ['cap_only.json'])

    def test_cli_keeps_all_as_q1_and_routes_dp(self):
        for kind in ('all', 'DP'):
            with self.subTest(model=kind), patch('sys.argv', ['main.py', '--model', kind]), \
                 patch('main.load_community', return_value=self.case[0]), \
                 patch('main.run_dp_cap_only') as dp_runner, patch('main.run_base_case') as q1_runner, \
                 redirect_stdout(io.StringIO()):
                main.main()
                self.assertEqual(dp_runner.call_count, int(kind == 'DP'))
                self.assertEqual(q1_runner.call_count, int(kind == 'all'))
        for option in ('--settlement', '--sensitivity=both', '--reference-diagnostics'):
            with self.subTest(option=option), patch('sys.argv', ['main.py', '--model', 'DP', option]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main.main()
            self.assertEqual(error.exception.code, 2)

    def test_budget_balance_configuration_and_cli(self):
        community = self.case[0]
        self.assertFalse(get_model_configuration(community, 'DP').budget_balance)
        self.assertTrue(get_model_configuration(community, 'DP', budget_balance=True).budget_balance)
        for kind in ('R', 'I', 'C'):
            with self.subTest(model=kind), self.assertRaisesRegex(ValueError, 'only supported for Model DP'):
                get_model_configuration(community, kind, budget_balance=True)
        with patch('sys.argv', ['main.py', '--model', 'DP', '--budget-balance']), \
             patch('main.load_community', return_value=community), \
             patch('main.run_dp_cap_only') as runner, redirect_stdout(io.StringIO()):
            main.main()
        self.assertTrue(runner.call_args.kwargs['budget_balance'])
        with patch('sys.argv', ['main.py', '--model', 'C', '--budget-balance']), \
             redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main.main()
        self.assertEqual(error.exception.code, 2)

    def test_budget_balance_analysis_and_separate_export(self):
        folder = self.temporary_output()
        export_dp_analysis(analyse_dp(*self.case), folder)
        original = (folder / 'cap_only.json').read_bytes()
        dp = self.case[-1]
        dp.budget_balance = True
        dp.internal_prices = np.array([2.75, 2.0])  # 2*2.75 - 2 = 3.5 DKK external bill.
        dp.solver_status = GRB.TIME_LIMIT
        dp.mip_gap = 0.01
        for member in self.case[0].members:
            own = dp.member_results[member.consumer_id]
            own.objective_DKK = float(dp.internal_prices @ own.net_exchange_kW
                                      + member.pv_marginal_cost * own.pv_kW.sum())
        result = analyse_dp(*self.case)
        self.assertAlmostEqual(result.summary['manager_surplus_DKK'], 0)
        self.assertTrue(result.summary['budget_balance_validation_passed'])
        self.assertFalse(result.summary['dp_proven_optimal'])
        export_dp_analysis(result, folder)
        self.assertEqual((folder / 'cap_only.json').read_bytes(), original)
        self.assertEqual({p.name for p in folder.iterdir()}, {'cap_only.json', 'budget_balance.json'})
        payload = json.loads((folder / 'budget_balance.json').read_text())
        self.assertEqual(payload['summary']['model_variant'], 'DP_budget_balance')

    def test_budget_balance_rejects_surplus_and_simultaneous_trade(self):
        dp = self.case[-1]
        dp.budget_balance = True
        with self.assertRaisesRegex(ValueError, 'hard budget balance'):
            analyse_dp(*self.case)
        # Add simultaneous trade in the export hour; adjust costs and payments
        # consistently so accounting identities alone cannot detect the problem.
        dp.community_import_kW[1] = 0.2
        dp.community_export_kW[1] = 1.2
        dp.objective_DKK = 3.71
        dp.internal_prices = np.array([2.78, 2.0])
        for member in self.case[0].members:
            own = dp.member_results[member.consumer_id]
            own.objective_DKK = float(dp.internal_prices @ own.net_exchange_kW
                                      + member.pv_marginal_cost * own.pv_kW.sum())
        with self.assertRaisesRegex(ValueError, 'simultaneous community import and export'):
            analyse_dp(*self.case)

    def test_exact_bb_metering_and_exceedance(self):
        for imp, exp, excess, feasible in ((2, 1, 1, False), (2, 0, 2, False),
                                            (2, 0, 1, True), (0, 1, 0, True)):
            with self.subTest(imp=imp, exp=exp, excess=excess), gp.Model() as model:
                model.Params.OutputFlag = 0
                opt = object.__new__(CommunityModel)
                opt.model, opt.T = model, range(1)
                opt.community = SimpleNamespace(contract=SimpleNamespace(capacity_limit_kW=[1]))
                opt.community_import = model.addVars(1, lb=imp, ub=imp)
                opt.community_export = model.addVars(1, lb=exp, ub=exp)
                opt.exceedance = model.addVars(1, lb=excess, ub=excess)
                model.addConstr(opt.exceedance[0] >= opt.community_import[0] - 1)
                opt._enforce_exact_bb_accounting()
                model.optimize()
                self.assertEqual(model.Status, GRB.OPTIMAL if feasible else GRB.INFEASIBLE)
                self.assertEqual(model.NumQConstrs, 0)

    def test_budget_balance_solver_status_handling(self):
        opt = object.__new__(CommunityModel)
        opt.config = SimpleNamespace(model_type='DP', budget_balance=True, individual_rationality=False)
        for status, label in ((GRB.INFEASIBLE, 'INFEASIBLE'), (GRB.TIME_LIMIT, 'TIME_LIMIT')):
            opt.model = SimpleNamespace(Status=status, SolCount=0, optimize=lambda: None)
            with self.subTest(status=status), self.assertRaisesRegex(RuntimeError, label):
                opt.solve()
        opt.model = SimpleNamespace(Status=GRB.TIME_LIMIT, SolCount=1,
                                    MIPGap=0.1, optimize=lambda: None)
        with patch.object(opt, '_extract_results', return_value='incumbent') as extract, \
             self.assertWarnsRegex(RuntimeWarning, 'not proven optimal'):
            self.assertEqual(opt.solve(), 'incumbent')
        extract.assert_called_once()

    def test_individual_rationality_configuration_and_cli(self):
        community = self.case[0]
        config = get_model_configuration(community, 'DP', budget_balance=True, individual_rationality=True)
        self.assertTrue(config.individual_rationality)
        self.assertFalse(get_model_configuration(community, 'DP', budget_balance=True).individual_rationality)
        for kind, bb in (('DP', False), ('R', True), ('I', True), ('C', True)):
            with self.subTest(model=kind), self.assertRaises(ValueError):
                get_model_configuration(community, kind, budget_balance=bb, individual_rationality=True)
        with patch('sys.argv', ['main.py', '--model', 'DP', '--budget-balance', '--individual-rationality']), \
             patch('main.load_community', return_value=community), \
             patch('main.run_dp_cap_only') as runner, redirect_stdout(io.StringIO()):
            main.main()
        self.assertTrue(runner.call_args.kwargs['individual_rationality'])
        for args in (['--model', 'DP', '--individual-rationality'],
                     ['--model', 'R', '--budget-balance', '--individual-rationality']):
            with self.subTest(args=args), patch('sys.argv', ['main.py'] + args), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main.main()
            self.assertEqual(error.exception.code, 2)

    def test_ir_rows_restrict_only_the_bb_model(self):
        community = load_community('base')
        refs = {cid: float(i + 1) for i, cid in enumerate(community.member_ids)}
        models = []
        try:
            for ir in (False, True):
                opt = CommunityModel(community, 'DP', budget_balance=True,
                                     individual_rationality=ir, reference_costs_DKK=refs).build()
                models.append(opt.model)
                opt.model.update()
                rows = [row for row in opt.model.getConstrs() if row.ConstrName.startswith('individual_rationality_')]
                self.assertEqual(len(rows), 16 if ir else 0)
                for cid in community.member_ids if ir else ():
                    row = opt.model.getConstrByName(f'individual_rationality_{cid}')
                    dual = opt.follower_dual_objectives[cid]
                    self.assertEqual(row.Sense, GRB.LESS_EQUAL)
                    self.assertAlmostEqual(row.RHS, refs[cid] - dual.getConstant())
                    actual = {opt.model.getRow(row).getVar(j).VarName: opt.model.getRow(row).getCoeff(j)
                              for j in range(opt.model.getRow(row).size())}
                    expected = {}
                    for j in range(dual.size()):
                        name = dual.getVar(j).VarName
                        expected[name] = expected.get(name, 0.0) + dual.getCoeff(j)
                    self.assertEqual(actual, {name: value for name, value in expected.items() if value != 0})
                self.assertIsNotNone(opt.model.getConstrByName('budget_balance'))
                self.assertEqual(opt.model.NumQConstrs, 0)
                self.assertFalse(opt.model.IsQP)
            self.assertEqual(models[1].NumConstrs - models[0].NumConstrs, 16)
            self.assertEqual(models[1].NumVars, models[0].NumVars)
            self.assertEqual(models[1].NumSOS, models[0].NumSOS)
            self.assertEqual(models[1].NumGenConstrs, models[0].NumGenConstrs)
        finally:
            for model in models:
                model.dispose()

    def test_ir_requires_complete_finite_reference_costs(self):
        opt = object.__new__(CommunityModel)
        opt.blocks = {'buyer': None, 'supplier': None}
        for refs in (None, {'buyer': 1.0}, {'buyer': 1.0, 'supplier': 2.0, 'extra': 3.0},
                     {'buyer': float('nan'), 'supplier': 1.0},
                     {'buyer': float('inf'), 'supplier': 1.0}):
            opt.reference_costs_DKK = refs
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                opt._build_individual_rationality()

    def test_ir_actual_cost_validation_and_export(self):
        folder = self.temporary_output()
        export_dp_analysis(analyse_dp(*self.case), folder)
        dp = self.case[-1]
        dp.budget_balance = True
        dp.internal_prices = np.array([2.75, 2.0])
        for member in self.case[0].members:
            own = dp.member_results[member.consumer_id]
            own.objective_DKK = float(dp.internal_prices @ own.net_exchange_kW
                                      + member.pv_marginal_cost * own.pv_kW.sum())
        export_dp_analysis(analyse_dp(*self.case), folder)
        previous = {path.name: path.read_bytes() for path in folder.iterdir()}
        dp.individual_rationality = True
        # The existing reference of -3 is below this supplier's -2.85 DP bill.
        with self.assertRaisesRegex(ValueError, 'supplier is worse off than Model I'):
            analyse_dp(*self.case)
        self.case[2]['supplier'].objective_DKK = -2.8
        result = analyse_dp(*self.case)
        self.assertTrue(result.summary['individual_rationality_validation_passed'])
        self.assertEqual(result.summary['worse_off_vs_I'], [])
        self.assertEqual(result.summary['ir_benchmark'], 'I')
        export_dp_analysis(result, folder)
        self.assertEqual({path.name for path in folder.iterdir()},
                         {'cap_only.json', 'budget_balance.json', 'budget_balance_ir.json'})
        for name, content in previous.items():
            self.assertEqual((folder / name).read_bytes(), content)
        # Verify the runner passes I costs after the three benchmarks.
        community, reference, individual, centralized, dp = self.case
        with patch('main.solve_community', side_effect=[reference, individual, centralized, dp]) as solver, \
             redirect_stdout(io.StringIO()):
            main.run_dp_cap_only(community, folder, budget_balance=True, individual_rationality=True)
        self.assertEqual([call.kwargs['model_type'] for call in solver.call_args_list], ['R', 'I', 'C', 'DP'])
        self.assertEqual(solver.call_args.kwargs['reference_costs_DKK'],
                         {cid: own.objective_DKK for cid, own in individual.items()})
        self.assertTrue(solver.call_args.kwargs['individual_rationality'])

    def test_feasibility_cli_uses_only_one_reference_solve(self):
        args = ['main.py', '--model', 'DP', '--budget-balance', '--individual-rationality', '--feasibility-check']
        with patch('sys.argv', args), patch('main.load_community', return_value=self.case[0]), \
             patch('main.solve_individual_contracts', return_value=self.case[2]) as solver, \
             patch('main.diagnose_bb_ir_feasibility') as diagnose, \
             patch('main.run_dp_cap_only') as ordinary, patch('main.export_dp_analysis') as export, \
             redirect_stdout(io.StringIO()):
            main.main()
        solver.assert_called_once_with(self.case[0], verbose=False)
        diagnose.assert_called_once_with(self.case[0], self.case[2], price_bound_extension=0.0)
        ordinary.assert_not_called()
        export.assert_not_called()
        for invalid in (['--model', 'DP', '--budget-balance'], ['--model', 'DP', '--individual-rationality'],
                        ['--model', 'C']):
            with self.subTest(args=invalid), patch('sys.argv', ['main.py', '--feasibility-check'] + invalid), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main.main()
            self.assertEqual(error.exception.code, 2)

    def test_feasibility_status_without_incumbent(self):
        for status, conclusion in ((GRB.INFEASIBLE, 'proven infeasible'),
                                   (GRB.TIME_LIMIT, 'unresolved'), (GRB.INTERRUPTED, 'unresolved')):
            model = Mock(Status=status, SolCount=0, Runtime=300.0)
            model.Params = SimpleNamespace(TimeLimit=300, MIPFocus=0, SolutionLimit=2000000000,
                                           MIPGap=1e-4, MIPGapAbs=1e-10)
            optimization = Mock(model=model)
            with self.subTest(status=status), patch('main.CommunityModel', return_value=optimization) as constructor, \
                 redirect_stdout(io.StringIO()):
                result = main.diagnose_bb_ir_feasibility(self.case[0], self.case[1], price_bound_extension=0.5)
            self.assertIn(conclusion, result['feasibility_conclusion'])
            self.assertNotIn('actual_community_cost_DKK', result)
            model.getObjective.return_value.getValue.assert_not_called()
            model.setObjective.assert_called_once_with(0.0, GRB.MINIMIZE)
            self.assertEqual((model.Params.TimeLimit, model.Params.MIPFocus, model.Params.SolutionLimit), (300, 1, 1))
            self.assertEqual(constructor.call_args.kwargs['price_bound_extension'], 0.5)
            self.assertTrue(constructor.call_args.kwargs['individual_rationality'])
            optimization.solve.assert_not_called()
            model.dispose.assert_called_once()

    def test_ir_slack_cli_activation_and_exclusivity(self):
        args = ['main.py', '--model', 'DP', '--budget-balance', '--individual-rationality', '--ir-slack-check']
        with patch('sys.argv', args), patch('main.load_community', return_value=self.case[0]), \
             patch('main.solve_individual_contracts', return_value=self.case[2]) as solver, \
             patch('main.diagnose_bb_ir_slacks') as diagnose, \
             patch('main.diagnose_bb_ir_feasibility') as feasibility, \
             patch('main.run_dp_cap_only') as ordinary, patch('main.export_dp_analysis') as export, \
             redirect_stdout(io.StringIO()):
            main.main()
        solver.assert_called_once_with(self.case[0], verbose=False)
        self.assertEqual(diagnose.call_args.args, (self.case[0], self.case[2]))
        self.assertEqual(diagnose.call_args.kwargs['output_dir'].name, 'bb_ir_I_delta_0')
        feasibility.assert_not_called()
        ordinary.assert_not_called()
        export.assert_not_called()
        for invalid in (args + ['--feasibility-check'], ['main.py', '--model', 'DP', '--ir-slack-check'],
                        ['main.py', '--model', 'C', '--ir-slack-check']):
            with self.subTest(args=invalid), patch('sys.argv', invalid), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main.main()
            self.assertEqual(error.exception.code, 2)

    def test_ir_slack_structure_and_no_incumbent_handling(self):
        community = load_community('base')
        refs = {cid: SimpleNamespace(objective_DKK=1.0) for cid in community.member_ids}
        for invalid in ({}, {**refs, community.member_ids[0]: SimpleNamespace(objective_DKK=float('nan'))}):
            with self.subTest(refs=invalid), patch('main.CommunityModel') as constructor, self.assertRaises(ValueError):
                main.diagnose_bb_ir_slacks(community, invalid)
            constructor.assert_not_called()
        for status, conclusion in ((GRB.TIME_LIMIT, 'unresolved'), (GRB.INFEASIBLE, 'not solely hard IR')):
            model = Mock(Status=status, SolCount=0, Runtime=300.0, ObjBound=0.0)
            model.Params = SimpleNamespace(TimeLimit=300, MIPFocus=0, SolutionLimit=2000000000,
                                           MIPGap=1e-4, MIPGapAbs=1e-10)
            # Constant linear stand-ins exercise construction without a solver run.
            model.addVars.return_value = {cid: gp.LinExpr(0.0) for cid in refs}
            optimization = Mock(model=model, blocks=dict.fromkeys(refs),
                                follower_dual_objectives={cid: gp.LinExpr(1.0) for cid in refs})
            with self.subTest(status=status), patch('main.CommunityModel', return_value=optimization) as constructor, \
                 redirect_stdout(io.StringIO()):
                report = main.diagnose_bb_ir_slacks(community, refs, price_bound_extension=2.0)
            self.assertTrue(constructor.call_args.kwargs['budget_balance'])
            self.assertFalse(constructor.call_args.kwargs['individual_rationality'])
            self.assertEqual(constructor.call_args.kwargs['price_bound_extension'], 2.0)
            model.addVars.assert_called_once_with(community.member_ids, lb=0.0, name='ir_slack')
            self.assertEqual(model.addConstr.call_count, 16)
            self.assertEqual({call.kwargs['name'] for call in model.addConstr.call_args_list},
                             {f'ir_relaxed_{cid}' for cid in refs})
            self.assertIsInstance(model.setObjective.call_args.args[0], gp.LinExpr)
            self.assertEqual(model.Params.SolutionLimit, 2000000000)
            self.assertEqual((model.Params.TimeLimit, model.Params.MIPFocus), (300, 1))
            model.getObjective.return_value.getValue.assert_not_called()
            self.assertNotIn('actual_community_cost_DKK', report)
            self.assertIn(conclusion, report['feasibility_conclusion'])
            model.dispose.assert_called_once()

    def test_bb_warm_start_cli_and_invalid_combinations(self):
        args = ['main.py', '--model', 'DP', '--budget-balance', '--individual-rationality',
                '--ir-slack-check', '--bb-warm-start']
        with patch('sys.argv', args), patch('main.load_community', return_value=self.case[0]), \
             patch('main.solve_individual_contracts', return_value=self.case[2]), \
             patch('main.diagnose_bb_ir_slacks') as diagnose, redirect_stdout(io.StringIO()):
            main.main()
        self.assertTrue(diagnose.call_args.kwargs['bb_warm_start'])
        self.assertEqual(diagnose.call_args.kwargs['output_dir'].name, 'bb_ir_I_delta_0')
        for invalid in (['main.py', '--bb-warm-start'],
                        [item for item in args if item != '--ir-slack-check']):
            with self.subTest(args=invalid), patch('sys.argv', invalid), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main.main()

    def test_bb_warm_start_preserves_full_solution_without_fixing_variables(self):
        """A real small MILP exercises both solves, starts, logs and checkpoints."""
        community = load_community('base')
        community.members = [community.members[0]]
        member = community.members[0]
        for name in ('hours', 'energy_price', 'pv_profile', 'pv_available',
                     'reference_load', 'load_upper_kWh', 'load_lower_kWh'):
            setattr(member, name, getattr(member, name)[:2].copy())
        member.min_daily_energy_kWh = float(member.reference_load.sum())
        community.contract.capacity_limit_kW = np.full(2, 10.0)
        refs = main.solve_community(community, model_type='R')
        optimization = CommunityModel(community, model_type='DP', budget_balance=True)
        actual_dispose = optimization.model.dispose
        directory = self.temporary_output()
        try:
            with patch('main.CommunityModel', return_value=optimization), \
                 patch.object(gp.Model, 'dispose'), redirect_stdout(io.StringIO()):
                report = main.diagnose_bb_ir_slacks(
                    community, refs, bb_warm_start=True, output_dir=directory)
            self.assertTrue(report['bb_seed']['validation_passed'])
            self.assertTrue(report['validation_passed'])
            self.assertIn('is feasible', report['feasibility_conclusion'])
            self.assertLessEqual(report['actual_total_ir_violation_DKK'], 1e-5)
            seed = {}
            for line in (directory / 'bb_start.sol').read_text().splitlines():
                if line and not line.startswith('#'):
                    name, value = line.split()
                    seed[name] = float(value)
            for name in seed:
                var = optimization.model.getVarByName(name)
                self.assertTrue(np.isfinite(var.Start))
            self.assertIsNotNone(report['priority_results']['cost'])
            self.assertTrue(any(name.endswith('_dual') for name in seed))
            self.assertTrue(any(name.endswith('_active') for name in seed))
            for var in optimization.model.getVars():
                if var.VType == GRB.BINARY:
                    self.assertEqual((var.LB, var.UB), (0, 1))
            self.assertFalse(any(row.ConstrName.startswith('individual_rationality_')
                                 for row in optimization.model.getConstrs()))
            self.assertEqual(json.loads((directory / 'diagnosis.json').read_text()), report)
            self.assertTrue((directory / 'ir_slack_best.sol').is_file())
            self.assertIn('MIP start', (directory / 'ir_slack.log').read_text())
        finally:
            actual_dispose()

    def test_ir_slack_accepts_excess_slack_in_a_time_limited_incumbent(self):
        """Slack coverage is sufficient; tightness is not a feasibility condition."""
        community, refs = self.case[:2]
        model = Mock(Status=GRB.TIME_LIMIT, SolCount=1, Runtime=300.0,
                     ObjVal=12.0, ObjBound=0.0, MIPGap=1.0)
        model.Params = SimpleNamespace(MIPGap=1e-4, MIPGapAbs=1e-10)
        model.getObjective.return_value.getValue.return_value = 3.5
        slack = {'buyer': SimpleNamespace(X=6.0), 'supplier': SimpleNamespace(X=6.0)}
        slack_vars = gp.Model(); slack_vars.Params.OutputFlag = 0
        # Gurobi expressions are needed to build the diagnostic objective/rows;
        # replace the return values with incumbent stand-ins only at optimize().
        symbolic = slack_vars.addVars(community.member_ids)
        model.addVars.return_value = symbolic
        blocks = {cid: SimpleNamespace(
            net_exchange={0: Mock(getValue=Mock(return_value=q)),
                          1: Mock(getValue=Mock(return_value=0.0))},
            physical_cost=Mock(getValue=Mock(return_value=0.0)),
            disutility_cost=Mock(getValue=Mock(return_value=0.0)))
            for cid, q in [('buyer', 2.0), ('supplier', -0.25)]}
        duals = {'buyer': gp.LinExpr(4.0), 'supplier': gp.LinExpr(-0.5)}
        opt = Mock(model=model, blocks=blocks, T=range(2), follower_dual_objectives=duals,
                   internal_prices={0: SimpleNamespace(X=2.0), 1: SimpleNamespace(X=2.0)},
                   objective_components={'procurement': Mock(getValue=Mock(return_value=3.5)),
                                         'penalty': Mock(getValue=Mock(return_value=0.0))})
        def incumbent():
            symbolic.update(slack)
        model.optimize.side_effect = incumbent
        model.getVars.return_value = []
        model.getAttr.return_value = []
        try:
            with patch('main.CommunityModel', return_value=opt), redirect_stdout(io.StringIO()):
                report = main.diagnose_bb_ir_slacks(community, refs)
            self.assertTrue(report['validation_passed'])
            self.assertAlmostEqual(report['actual_total_ir_violation_DKK'], 2.5)
            self.assertEqual(report['best_total_ir_slack_DKK'], 12.0)
            self.assertIn('unresolved', report['feasibility_conclusion'])
        finally:
            slack_vars.dispose()

    def test_feasibility_solution_limit_checks_actual_cost(self):
        self.case[1]['supplier'].objective_DKK = -2.8
        for first_price in (2.75, 4.0):
            model = Mock(Status=GRB.SOLUTION_LIMIT, SolCount=1, Runtime=12.5, ObjVal=0.0)
            model.Params = SimpleNamespace()
            model.getObjective.return_value.getValue.return_value = 3.65
            blocks = {}
            for member in self.case[0].members:
                own = self.case[-1].member_results[member.consumer_id]
                blocks[member.consumer_id] = SimpleNamespace(
                    physical_cost=Mock(getValue=Mock(return_value=member.pv_marginal_cost * own.pv_kW.sum())),
                    disutility_cost=Mock(getValue=Mock(return_value=0.0)),
                    net_exchange={t: Mock(getValue=Mock(return_value=float(net)))
                                  for t, net in enumerate(own.net_exchange_kW)})
            optimization = Mock(model=model, T=range(2), blocks=blocks,
                                internal_prices={0: SimpleNamespace(X=first_price), 1: SimpleNamespace(X=2.0)},
                                objective_components={'procurement': Mock(getValue=Mock(return_value=0.5)),
                                                      'penalty': Mock(getValue=Mock(return_value=3.0))})
            with self.subTest(price=first_price), patch('main.CommunityModel', return_value=optimization), \
                 redirect_stdout(io.StringIO()):
                if first_price == 4.0:
                    with self.assertRaisesRegex(ValueError, 'failed independent'):
                        main.diagnose_bb_ir_feasibility(self.case[0], self.case[1])
                else:
                    result = main.diagnose_bb_ir_feasibility(self.case[0], self.case[1])
                    self.assertEqual(result['solver_status_name'], 'SOLUTION_LIMIT')
                    self.assertTrue(result['validation_passed'])
                    self.assertAlmostEqual(result['actual_community_cost_DKK'], 3.65)
                    self.assertAlmostEqual(result['bb_residual_DKK'], 0.0)
                    self.assertEqual(result['violating_member_count'], 0)


    def test_price_bound_extension_validation_and_forwarding(self):
        from src.model import solve_community

        community = load_community('base')
        for delta in (-0.1, float('nan'), float('inf'), -float('inf')):
            with self.subTest(delta=delta), patch('src.model.gp.Model') as constructor:
                with self.assertRaises(ValueError):
                    CommunityModel(community, 'DP', price_bound_extension=delta)
                constructor.assert_not_called()
        for kind in ('R', 'I', 'C'):
            with self.subTest(model=kind), patch('src.model.gp.Model') as constructor:
                with self.assertRaises(ValueError):
                    CommunityModel(community, kind, price_bound_extension=0.5)
                constructor.assert_not_called()
                CommunityModel(community, kind)  # Zero remains valid for Q1.
        with patch('src.model.CommunityModel') as constructor:
            solve_community(community, model_type='DP', budget_balance=True,
                            individual_rationality=True, reference_costs_DKK={'buyer': 1},
                            price_bound_extension=2.0)
        self.assertEqual(constructor.call_args.kwargs['price_bound_extension'], 2.0)
        self.assertTrue(constructor.call_args.kwargs['budget_balance'])
        self.assertTrue(constructor.call_args.kwargs['individual_rationality'])
        constructor.return_value.build.assert_called_once()
        constructor.return_value.solve.assert_called_once()

    def test_extension_changes_only_price_bounds(self):
        community = load_community('base')
        refs = {cid: 100.0 for cid in community.member_ids}
        baseline = None
        for delta in (0.0, 0.5, 2.0):
            opt = CommunityModel(community, 'DP', budget_balance=True,
                                 individual_rationality=True, reference_costs_DKK=refs,
                                 price_bound_extension=delta)
            try:
                opt.build()
                model = opt.model
                model.update()
                member = community.members[0]
                discount = 1 - community.contract.tariff_discount_ratio
                lower = member.energy_price - discount * member.export_tariff
                upper = (member.energy_price + discount * member.import_tariff
                         + community.contract.penalty_DKK_per_kWh)
                np.testing.assert_array_equal([opt.internal_prices[t].LB for t in opt.T], lower - delta)
                np.testing.assert_array_equal([opt.internal_prices[t].UB for t in opt.T], upper + delta)
                # All linear rows (including BB, IR and KKT), objective and
                # non-price variable bounds must be identical; no optimization.
                structure = (
                    [(row.ConstrName, row.Sense, row.RHS,
                      [(model.getRow(row).getVar(j).VarName, model.getRow(row).getCoeff(j))
                       for j in range(model.getRow(row).size())]) for row in model.getConstrs()],
                    [(v.VarName, v.VType, v.Obj,
                      None if v.VarName.startswith('internal_price[') else (v.LB, v.UB))
                     for v in model.getVars()],
                    model.NumSOS, model.NumGenConstrs, model.ObjCon, model.ModelSense)
                if baseline is None:
                    baseline = structure
                else:
                    self.assertEqual(structure, baseline)
                self.assertEqual(model.Params.TimeLimit, 300)
                self.assertEqual(model.Params.MIPGap, 1e-6)
            finally:
                opt.model.dispose()

    def test_extended_analysis_and_exports_protect_baselines(self):
        folder = self.temporary_output()
        for variant in ('DP_cap_only', 'DP_budget_balance', 'DP_budget_balance_ir'):
            baseline = analyse_dp(*self.case)
            baseline.summary['model_variant'] = variant
            path = export_dp_analysis(baseline, folder)
            original = path.read_bytes()
            for delta, label in ((0.5, '0p5'), (2.0, '2')):
                case = copy.deepcopy(self.case)
                dp = case[-1]
                dp.price_bound_extension = delta
                dp.best_bound_DKK = 3.6
                # Use the extended upper bound, outside the original interval.
                dp.internal_prices[0] = 4.2 + delta
                for member in case[0].members:
                    own = dp.member_results[member.consumer_id]
                    own.objective_DKK = float(dp.internal_prices @ own.net_exchange_kW
                                             + member.pv_marginal_cost * own.pv_kW.sum())
                result = analyse_dp(*case)
                result.summary['model_variant'] = variant
                output = export_dp_analysis(result, folder)
                self.assertEqual(output, folder / 'price_bound_sensitivity' / f'delta_{label}' / path.name)
                self.assertEqual(path.read_bytes(), original)
                payload = json.loads(output.read_text())
                self.assertEqual(set(payload), {'summary', 'hourly', 'members'})
                self.assertEqual(payload['summary']['price_bound_extension_DKK_per_kWh'], delta)
                self.assertEqual(payload['summary']['best_bound_DKK'], 3.6)
                dp.price_bound_extension = 0.0
                with self.assertRaisesRegex(ValueError, 'configured price bounds'):
                    analyse_dp(*case)

    def test_runner_forwards_extension_only_to_dp(self):
        community, reference, individual, centralized, dp = self.case
        dp.price_bound_extension = 0.5
        folder = self.temporary_output()
        with patch('main.solve_community', side_effect=[reference, individual, centralized, dp]) as solver, \
             redirect_stdout(io.StringIO()):
            main.run_dp_cap_only(community, folder, price_bound_extension=0.5)
        self.assertEqual([call.kwargs['model_type'] for call in solver.call_args_list], ['R', 'I', 'C', 'DP'])
        for call in solver.call_args_list[:3]:
            self.assertNotIn('price_bound_extension', call.kwargs)
        self.assertEqual(solver.call_args.kwargs['price_bound_extension'], 0.5)
        self.assertFalse((folder / 'cap_only.json').exists())
        self.assertTrue((folder / 'price_bound_sensitivity' / 'delta_0p5' / 'cap_only.json').exists())

    def test_extension_cli_routes_and_invalid_values(self):
        for option, target in ((None, 'run_dp_cap_only'),
                               ('--feasibility-check', 'diagnose_bb_ir_feasibility'),
                               ('--ir-slack-check', 'diagnose_bb_ir_slacks')):
            args = ['main.py', '--model', 'DP', '--budget-balance',
                    '--individual-rationality', '--price-bound-extension', '0.5']
            if option:
                args.append(option)
            with self.subTest(option=option), patch('sys.argv', args), \
                 patch('main.load_community', return_value=self.case[0]), \
                 patch('main.solve_individual_contracts', return_value=self.case[2]), \
                 patch(f'main.{target}') as runner, redirect_stdout(io.StringIO()):
                main.main()
            self.assertEqual(runner.call_args.kwargs['price_bound_extension'], 0.5)
        for kind, value in (('DP', '-1'), ('DP', 'nan'), ('DP', 'inf'), ('DP', '-inf'),
                            ('R', '0.5'), ('I', '0.5'), ('C', '0.5'), ('all', '2')):
            with self.subTest(model=kind, value=value), \
                 patch('sys.argv', ['main.py', '--model', kind, f'--price-bound-extension={value}']), \
                 patch('main.load_community') as loader, redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as error:
                main.main()
            self.assertEqual(error.exception.code, 2)
            loader.assert_not_called()

if __name__ == '__main__':
    unittest.main()
