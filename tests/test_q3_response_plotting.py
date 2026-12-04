import csv
import json
from pathlib import Path
import shutil

import pytest

import main as main_module
import src.plotting as plotting_module
from src.plotting import (
    load_q3_response_plot_data,
    plot_q3_response_cost_decomposition,
    plot_q3_response_cost_distribution,
    plot_q3_response_import_profiles,
    plot_q3_response_manager_surplus,
)


METHODS = ('optimistic', 'independent', 'pessimistic')


def _write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def fixed_price_response_data(tmp_path):
    root = tmp_path / 'uncertain_N2_seed2026'
    scenario_ids = [10, 11]
    probabilities = {'10': 0.25, '11': 0.75}
    for method_index, method in enumerate(METHODS):
        folder = root / method
        folder.mkdir(parents=True)
        metadata = {
            'community': 'base',
            'day': 'd1',
            'price_source': 'test prices',
            'response_method': method,
            'response_mode': 'all',
            'scenario_count': 2,
            'seed': 2026,
            'scenario_ids': scenario_ids,
            'scenario_probabilities': probabilities,
            'optimal_face_tolerance_DKK': 1e-6,
            'constraint_tolerance': 1e-6,
            'objective_reconstruction_tolerance_DKK': 1e-5,
        }
        (folder / 'evaluation_metadata.json').write_text(
            json.dumps(metadata), encoding='utf-8'
        )

        scenario_rows = []
        hourly_rows = []
        for scenario_index, scenario_id in enumerate(scenario_ids):
            components = {
                'energy_market_DKK': 10.0 + scenario_index + method_index,
                'grid_tariffs_DKK': 2.0,
                'pv_production_DKK': 3.0,
                'disutility_DKK': 4.0,
                'congestion_penalty_DKK': 5.0,
            }
            total = sum(components.values())
            scenario_rows.append({
                'scenario_id': scenario_id,
                'probability': probabilities[str(scenario_id)],
                'total_community_objective_DKK': total,
                **components,
                'manager_surplus_DKK': 20.0 - total,
            })
            for hour in range(1, 25):
                hourly_rows.append({
                    'scenario_id': scenario_id,
                    'probability': probabilities[str(scenario_id)],
                    'hour': hour,
                    'internal_price_DKK_per_kWh': 0.4 + hour / 100,
                    'community_import_kW': hour + scenario_index + method_index,
                    'capacity_limit_kW': 30.0,
                })
        _write_csv(folder / 'scenario_metrics.csv', scenario_rows)
        _write_csv(folder / 'hourly_metrics.csv', hourly_rows)
        expected_cost = sum(
            probabilities[str(row['scenario_id'])]
            * row['total_community_objective_DKK']
            for row in scenario_rows
        )
        _write_csv(folder / 'summary_metrics.csv', [{
            'expected_community_objective_DKK': expected_cost,
        }])
    return root


@pytest.mark.parametrize("mode", ["both", "all"])
def test_q3_response_plots_load_aligned_methods_and_export_figures(
    fixed_price_response_data, tmp_path, mode
):
    if mode == "both":
        for method in ("optimistic", "independent"):
            metadata = fixed_price_response_data / method / "evaluation_metadata.json"
            settings = json.loads(metadata.read_text())
            settings["response_mode"] = mode
            metadata.write_text(json.dumps(settings))
        # A previous all-method run may still have pessimistic files.
    data = load_q3_response_plot_data(fixed_price_response_data)
    assert tuple(data['methods']) == (METHODS if mode == "all" else METHODS[:2])
    output = tmp_path / 'figures'

    plot_q3_response_cost_decomposition(data, output)
    plot_q3_response_import_profiles(data, output)
    plot_q3_response_cost_distribution(data, output)
    plot_q3_response_manager_surplus(data, output)

    for stem in (
        'q3_response_cost_decomposition',
        'q3_response_import_profiles',
        'q3_response_cost_distribution',
        'q3_response_manager_surplus',
    ):
        assert (output / f'{stem}.pdf').is_file()
        assert (output / f'{stem}.png').is_file()


def test_q3_response_plot_loader_rejects_probability_mismatch(fixed_price_response_data):
    path = Path(fixed_price_response_data) / 'independent' / 'scenario_metrics.csv'
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows[0]['probability'] = '0.5'
    _write_csv(path, rows)

    with pytest.raises(ValueError, match='scenario probability differs from metadata'):
        load_q3_response_plot_data(fixed_price_response_data)


def test_q3_response_plot_loader_rejects_price_vector_mismatch(fixed_price_response_data):
    path = Path(fixed_price_response_data) / 'pessimistic' / 'hourly_metrics.csv'
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['internal_price_DKK_per_kWh'] = str(
            float(row['internal_price_DKK_per_kWh']) + 0.01
        )
    _write_csv(path, rows)

    with pytest.raises(ValueError, match='fixed-price vector differs'):
        load_q3_response_plot_data(fixed_price_response_data)


def test_q3_saved_plot_scope_routes_to_fixed_price_exports_only(
    fixed_price_response_data, tmp_path, monkeypatch
):
    output_dir = tmp_path / 'base' / 'd1'
    evaluation_dir = output_dir / 'Q3' / 'fixed_price' / fixed_price_response_data.name
    evaluation_dir.parent.mkdir(parents=True)
    shutil.copytree(fixed_price_response_data, evaluation_dir)
    calls = []

    for name in (
        'plot_q3_response_cost_decomposition',
        'plot_q3_response_import_profiles',
        'plot_q3_response_cost_distribution',
        'plot_q3_response_manager_surplus',
    ):
        monkeypatch.setattr(
            plotting_module, name,
            lambda data, folder, plot_name=name: calls.append((plot_name, folder)),
        )
    monkeypatch.setattr(
        main_module, '_q3_saved_runs',
        lambda *args, **kwargs: pytest.fail('postprocessing plots should not be loaded'),
    )

    main_module.run_q3_saved_plots(
        output_dir, plot_scope='fixed-price-responses', scenario_count=2, seed=2026
    )

    assert len(calls) == 4
    assert all(
        folder == output_dir / 'Q3' / 'figures' / 'fixed_price' / evaluation_dir.name
        for _, folder in calls
    )
