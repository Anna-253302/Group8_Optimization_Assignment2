# 46750 - Assignment 2: An Energy Community as a Flexibility Provider

Group 8's implementation of **Assignment 2** of *46750 - Optimization in Modern Power Systems* (DTU).
Q1 implements R, I and C with settlement and contract studies. Q2 studies
deterministic dynamic pricing, and Q3 compares pricing under uncertain preferences.
The assignment text (*Assignment 2 - Instructions* in DTU Learn) is the reference for the questions; this
README documents the data and the code conventions.

**Getting your own copy.** Download the package from DTU Learn (or use the template repository, if one is
announced, with **Use this template -> Create a new repository**). Using the Python code is recommended but
not required; the input data in `data/` must be used as provided, and the scenarios of Question 3
must be drawn with the rules of the uncertainty file (the module in `src/` implements them exactly).

**Submitting your code.** As in Assignment 1: attach your complete project code as a single `.zip` to your
submission in DTU Learn, or give the link to your group's repository on the front page of your report
(accessible to the graders, not modified after the deadline). The README must let the graders reproduce
every number and figure of the report with one command per experiment; the scenarios you generate and any
data you add are part of the code deliverable and must be documented here.

## 1. Setup

### 1.1 Python environment

Use one of the two options (both install the same packages).

**Option A - pip and venv**
```bash
python -m venv venv
source venv/bin/activate            # macOS / Linux
# venv\Scripts\activate.bat         # Windows cmd
# venv\Scripts\Activate.ps1         # Windows PowerShell
pip install -r requirements.txt
```

**Option B - conda**
```bash
conda env create -f environment.yaml
conda activate 46750-a2
```

### 1.2 Gurobi licence

The code uses [Gurobi](https://www.gurobi.com) through the `gurobipy` package. **The restricted licence
shipped with the package (2000 variables/constraints) is not large enough for Questions 2 and 3** - sixteen
members' KKT systems with binaries, replicated per scenario. Request the
free [academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/) with your DTU
e-mail and activate it with `grbgetkey <your-key>` (on the DTU network or VPN) before you start. Every member's
problem is a linear program, so the single-level reformulations of Questions 2-3 are mixed-integer linear programs (KKT
conditions, big-M or SOS1 complementarity, strong-duality linearization of the payments); use a time limit and a MIP gap.

### 1.3 Check that everything works
```bash
python main.py                  # solves R, I and C for the base case
python main.py --model none --members  # inspect member inputs without solving
python main.py --model none --demo     # inspect the Question 3 scenario demonstration
```

### Report workflows

Run the commands from the repository root.

| Workflow | Command | Output |
|---|---|---|
| Q1 base case and settlement | `python main.py --day d1 --settlement` | `results/base/d1/` |
| Q1 contract sensitivity | `python main.py --day d1 --sensitivity both` | `results/base/d1/sensitivity/` |
| Q2 cap-only pricing | `python main.py --day d1 --model DP` | `results/base/d1/DP/` |
| Q2 report tables and figures | `python reproduction/q2_review.py --results-zip '/path/to/Q3(2).zip'` | `results/base/d1/DP/report_fixed_dispatch/` |
| Q3 risk-neutral five-scenario fit | `python main.py --day d1 --q3-optimize --q3-soft-ir expected --q3-scenario-count 5 --q3-seed 1` | `results/base/d1/Q3/stochastic/` |
| Q3 common test-day evaluation | `python main.py --day d1 --q3-postprocess --q3-response-mode both` | `results/base/d1/Q3/postprocessing/` |
| Q3 report figures from saved test-day outcomes | `python main.py --day d1 --q3-plots --q3-plot-scope report` | `results/base/d1/Q3/figures/report/` |
| Model, accounting and workflow checks | `python -m pytest -q` | Test summary |

For the Q3 report figures, use the saved evaluations of the matched nominal,
risk-neutral, moderate CVaR and scenario-wise IR prices. The plot command
checks the common test sample and computes member losses against Model I.
Experiment settings and run selection live in the driver. Metrics live in
`src/analysis.py`, and the figures live in `src/plotting.py`.

### 1.4 Question 1: internal settlement and individual rationality

Run the base-case dispatch and settlement with both member benchmarks:

```bash
python main.py --model all --day d1 --settlement
```

The current unified Q1 LPs also exceed the restricted Gurobi licence size; use
the academic licence for this command. All models use one-hour intervals and
cyclic batteries (`SoC[24] = SoC[0]`). Settlement changes no dispatch decisions.

`analyse_settlement` in `src/analysis.py` uses C's existing balance duals. The balance is
`P_imp - P_exp == sum(q_i)`, so the internal price is Gurobi's `Pi`, with no
sign flip for this formulation. A member pays `sum_t Pi[t] * q_i[t]` and also
bears its own PV production cost and load disutility. It does not pay external
tariffs or penalties again. Positive payments are paid to the manager; negative
payments are receipts from the manager. Positive gains mean savings against R
or I; individual rationality allows a numerical tolerance of 1e-5 DKK.

The manager's surplus is payments collected minus its external energy, tariff
and penalty bill. Budget balance means equality within that tolerance, not just
nonnegative revenue. Internal transfers cancel when the members and manager
are considered together. Therefore:

`sum(settled member costs) = C dispatch objective + manager surplus`.

The command validates this identity, the power balance, external marginal-price
conditions (including the dual sign), absolute deviations and cost breakdowns.
With the present single-meter soft-cap formulation, it also verifies that the
manager's surplus equals the cap rent, `sum_t cap[t] * max(Pi[t] - import_price[t], 0)`.
It writes the following under `results/base/d1/` (or the selected community/day):

| File | Content |
|---|---|
| `settlement_members.csv` | Costs under R and I, C payments and local costs, settled costs, gains and individual-rationality flags for every member |
| `settlement_hourly.csv` | Internal/external prices, cap and exchange, hourly receipts, external bill and manager surplus |
| `settlement_summary.json` | Manager budget, members worse off against each benchmark, totals and accounting residual |
| `cost_breakdown.csv` | Energy, tariffs, PV, disutility and penalties for R, I and C; internal payments are excluded |
| `settlement_prices.png/.pdf` | Internal price against external prices, with cap hours shaded |
| `settlement_member_gains.png/.pdf` | Gains against R and I, grouped by disutility class |

No surplus is redistributed in Q1. A collective gain does not establish
individual rationality. LP schedules and duals can be nonunique: these results
refer to the particular optimal solution returned by the solver, rather than
claiming uniqueness. Q2 uses the member benchmarks and studies price design.

Run the accounting checks without solving the full community:

```bash
python -m pytest -q
```

### 1.5 Question 1: contract sensitivity

The experiment also saves `report_contract_sensitivity.png/.pdf` in each study
directory. The discount version shows costs only; its unchanged peaks and
exceedances can be stated in the report text. The cap version shows costs and
metered peaks for the sampled range `0.8 <= f <= 2.5`, which includes the base
case and both default break-even brackets. A custom sweep with no points in
that range uses its full range. Break-even labels show rounded bracket
midpoints; exact brackets remain in `study.json`.

The existing `costs_and_exceedance.png/.pdf`, `settlement_sensitivity.png/.pdf`
and all CSV/JSON results retain the complete sweep, including the slack-cap
limit. The display window changes neither the experiments nor their results.
R, I and C use the same blue/orange/green colours as the original import plot.

For the Q1 report, use the base-case cost table and hourly import figure,
the two `report_contract_sensitivity` figures, the member-gain figure and a
manager-budget table. Use the full-range and hourly-price figures as supporting
material when needed. Explain the R/I versus C metering difference, and keep
community dispatch cost separate from members' settled costs.

Run the two one-at-a-time studies, including an optimal-face reference diagnostic:

```bash
python main.py --day d1 --sensitivity both --reference-diagnostics
```

For separate experiments:

```bash
python main.py --day d1 --sensitivity discount --reference-diagnostics
python main.py --day d1 --sensitivity cap --reference-diagnostics
```

The discount study varies beta from 0 to 1 (steps of 0.1, plus the base 0.75),
holding the cap and 10 DKK/kWh penalty fixed. The cap study holds beta=0.75 and
the penalty fixed, and varies the absolute energy factor f over
`0.8, 1, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2, 2.5, 3, 4, 6, 8`.
For the supplied d1 cap, `cap = 9.39 * f / 1.3` kW; f is not a multiplier of
9.39 kW. The larger values show the slack-cap limit; they are diagnostic
endpoints rather than recommendations to increase feeder capacity.

Hypotheses specified before the runs: larger discounts and looser caps cannot
increase the optimal I/C costs; R's dispatch and cost are unchanged; C cannot
cost more than I under the same contract. A collective saving need not reach
each member through dual settlement. Member gains and manager rent need not
vary monotonically. Both worth-signing and not-worth-signing regimes should
appear, with binding and slack caps.

Every variation is a deep copy; the provided input files are unchanged. R is
solved once and its schedule is reused for every point. Individual cap shares
are held fixed and cap profiles are rebuilt proportionally when f changes.
The provided shares are rounded to six decimals and sum to 1.000001; their
existing convention and the model's 1e-4 kW cap-sum tolerance are retained to
keep the base case reproducible.

The code first evaluates the coarse grid and then refines observed aggregate
break-even crossings against R to brackets no wider than 0.005 in beta or f.
It does not infer a threshold when no crossing occurs in the sampled range.
Use `--no-refine` for only the coarse grid. Custom coarse values are supported:

```bash
python main.py --sensitivity discount --discount-values 0 0.25 0.5 0.75 1
python main.py --sensitivity cap --cap-factors 0.8 1.3 2 4 8
```

Outputs are in `results/<community>/<day>/sensitivity/discount/` and `cap/`:

| File | Content |
|---|---|
| `metrics.csv` | R/I/C costs and components, savings, peak, gross-metered and net-feeder exceedance, contractual breaches and C's settlement outcomes |
| `member_benefits.csv` | All members' settled costs, gains and IR flags at every evaluated parameter value |
| `study.json` | Fixed parameters, sampled values, break-even brackets, validation checks, reference diagnostic and elapsed times |
| `costs_and_exceedance.png/.pdf` | Costs, aggregate metered exceedance and peaks against the parameter |
| `settlement_sensitivity.png/.pdf` | Manager surplus and members not worse off against R and I |

Positive savings are reductions relative to the named model. Costs mean the
community dispatch objective, excluding internal transfers. Members not worse
off have settled cost at most their own R/I optimum within 1e-5 DKK; they are
not necessarily strictly better off. The manager's surplus is not redistributed.
Counts refer to the optimal dispatch/duals returned by the solver, not every
possible optimal settlement. At beta=1, the external tariff spread vanishes
and gross-meter decompositions can be additionally nonunique.

R/I aggregate-metered exceedance is `sum_t max(sum_i import_i,t - cap_t, 0)`;
I's contractual exceedance is instead `sum_i,t max(import_i,t - cap_i,t, 0)`.
C's contractual exceedance uses its shared-meter import. R has no contractual
breach or penalty. Net-feeder diagnostics use the positive part of aggregate
net exchange and do not introduce a network model.

`--reference-diagnostics` calls `reference_exceedance_range` in `src/model.py`.
It builds a separate R model, fixes its economic objective
at its optimum and bounds hourly imports. When no hour can switch sides of the
cap, exceedance is affine on this optimal face and two LPs certify its min/max.
A differing reference exceedance is labelled `ALT OPT` only when both values
lie in this certified interval, the economic optimum matches and the primary
benchmark checks pass. Otherwise it remains `FAIL`; tolerances are unchanged.
The diagnostic neither changes the reference dispatch nor tunes it toward the
provided number. It can also be run alongside the existing settlement command:

```bash
python main.py --model all --day d1 --settlement --reference-diagnostics
```

### 1.6 Question 2: Dynamic Pricing, Cap Only

Run the deterministic DP experiment and its R/I/C benchmarks with:

```bash
python main.py --model DP --day d1
```

The existing `--community` and `--verbose-solver` options also apply. Each of
DP, R, I and C is solved once. `--model all` remains the Q1 R/I/C workflow;
the Q1-only `--settlement`, `--sensitivity` and `--reference-diagnostics` options
cannot be combined with `--model DP`.

DP Cap Only optimizes one hourly internal price shared by all members. It uses
C's shared meter, discounted tariffs, soft import cap and community objective,
and enforces optimal consumer LP responses through KKT indicator constraints.
Follower responses are optimistic: the manager may select among equally optimal
responses. Prices and schedules can differ from C even when community costs agree;
these differences do not establish a precise number of indifferent hours.
The DP solver uses a 300-second time limit and relative MIP gap of `1e-6`.
Reports distinguish a proven optimum (within solver tolerance) from a feasible
incumbent after early termination, and include the actual status and gap.

Budget balance and individual rationality against R/I are **evaluated, not
enforced**. Member bills are internal payments plus PV cost and disutility.
Manager surplus is payments minus the external energy, discounted tariffs and
DSO penalties; no surplus is redistributed. The accounting identity checked is
`sum(DP member bills) = DP community objective + manager surplus`.
The C-specific cap-rent identity is not imposed on DP prices.

DP writes exactly one file: `results/<community>/<day>/DP/cap_only.json`.
It contains three keys:

| Key | Content |
|---|---|
| `summary` | R/I/C/DP objectives, C/DP cost breakdowns, efficiency loss, meter metrics, solver status/gap, price differences, manager budget, participation diagnostics, units, tolerances and validation |
| `hourly` | DP optimized prices, C balance duals (Pi without a sign flip), external prices, C/DP imports/exports, cap, payments and hourly manager budget |
| `members` | Metadata, R/I benchmarks, DP payments/local costs, gains and IR flags for every member |

No DP CSVs or plots are generated automatically. Existing output files are left
in place for manual cleanup. Shared comparison plots will be added later.

For **DP + Budget Balance**, use the same experiment runner with:

```bash
python main.py --model DP --day d1 --budget-balance
```

Cap Only remains the default. BB is a hard equality between internal payments
and the external grid bill; payments use the existing linear follower dual
objectives minus local costs. The community objective and price bounds are
unchanged, and IR is not enforced. BB-only SOS1/indicator constraints prevent
simultaneous import/export and force exact positive-part cap exceedance.
This variant writes only `results/<community>/<day>/DP/budget_balance.json`,
without overwriting the Cap Only result. Analysis independently checks BB using
actual prices and exchanges. Infeasibility or no incumbent raises an explicit
solver-status error without writing a successful result or relaxing BB. A
time-limited incumbent is reported with its actual gap, not as a proven optimum.

For **DP + BB + Individual Rationality**, run:

```bash
python main.py --model DP --day d1 --budget-balance --individual-rationality
```

IR requires each member's total DP bill (internal payment plus PV cost and
disutility) to be no greater than its Model I cost under the same individual
contracts. The runner solves R/I/C before DP and passes the Model I member costs into 16 linear inequalities on the existing follower
dual objectives. IR requires BB; neither KKT, the objective nor price bounds
change. Analysis independently checks actual member bills against I within
`1e-5` DKK and retains all BB checks. This variant writes only
`results/<community>/<day>/DP/budget_balance_ir.json`, preserving the other
variants. A proven infeasible result is distinguished from a time limit without
an incumbent; neither produces a successful result JSON. A time-limited feasible
incumbent reports its actual status/gap. No requirements are automatically relaxed.

To diagnose the unresolved BB+IR case, run the two-stage warm-start experiment:

```bash
python main.py --model DP --day d1 --budget-balance --individual-rationality --ir-slack-check --bb-warm-start
```

The optional BB start establishes a feasible balanced price and dispatch.
The first optimization priority then minimizes the sum of nonnegative Model I
shortfalls. The second minimizes community cost under the best shortfall
ceiling found plus 1e-6 DKK. Each priority uses `--dp-time-limit` seconds.
If the first priority finds no feasible incumbent, it records the status
and the second priority is skipped. If the shortfall bound does not certify
the incumbent, the second result is conditional on the best shortfall found.

Files are saved under
`results/<community>/<day>/DP/diagnostics/bb_ir_I_delta_0/`:

| File | Purpose |
|---|---|
| `bb.log`, `ir_slack.log` | Separate solver logs; check the second for acceptance of the MIP start |
| `bb_start.sol` | Full BB solution, including KKT duals and binaries |
| `ir_slack_best.sol` | Full validated slack solution, if found |
| `diagnosis.json` | BB seed, solver status/bound/gap, actual community cost, member violations/slacks and accounting checks |

Keep the base-case bounds first (`delta=0`). A later
`--price-bound-extension 0.5` run is saved separately as `bb_ir_I_delta_0p5`.
Repeated runs at the same delta reuse the same filenames (Gurobi may append
to existing logs); retain the preceding run separately if it is needed.

A validated solution with actual IR violations within tolerance establishes
BB+IR feasibility. A certified positive lower bound on total slack rules out
exact zero slack under the chosen assumptions. A positive-slack incumbent
with a zero lower bound leaves feasibility unresolved. Excess slack in an
early incumbent is allowed: actual IR violations must be covered by the
slacks, but the slacks need not already be minimal. The run uses Model I as the
outside option and does not introduce individual compensation transfers.

Analysis checks hourly power balance, nonnegative meter flows, actual positive-part
cap exceedance, both community cost breakdowns, member bills, payment aggregation,
the manager accounting identity and C's lower-bound cost. Checks use absolute
`1e-5` tolerances (DKK or kW/kWh as applicable), with zero relative tolerance;
failed validations raise errors. JSON excludes NaN/Infinity; an unavailable MIP
gap is `null`. Unit tests exercise transfers, diagnostic gains, validation failures,
early-termination reporting and exports. Run them with
`python -m pytest -q`, and run the Q1 regression with
`python main.py --model all --day d1 --settlement`.

### 1.7 Question 3: Fixed-Price Evaluation Under Preference Uncertainty

The report's fixed-price diagnostic uses the Model C supporting prices
from the Q2 report workflow. Replay the nominal case and 100 draws with
seed 2026, then generate the diagnostic figures:

```bash
python reproduction/q2_review.py --results-zip '/path/to/Q3(2).zip'
python main.py --q3-evaluate --day d1 --q3-price-file results/base/d1/DP/report_fixed_dispatch/cap_only.json --q3-scenario-count 100 --q3-seed 2026 --q3-response-mode both
python main.py --q3-plots --q3-plot-scope fixed-price-responses --day d1 --q3-scenario-count 100 --q3-seed 2026
```

The evaluation writes both the nominal and uncertain results. Omit
`--q3-price-file` to use the usual `results/base/d1/DP/cap_only.json`
from a standalone DP solve.
`--q3-response-mode` accepts `independent`, `optimistic`, `pessimistic`, `both`,
or `all`. `both` preserves its original meaning (independent plus optimistic);
`all` evaluates all three methods using identical prices and scenario
realizations and requires the unrestricted licence for the full-size
pessimistic problem. The plotting command accepts either `both` or `all`.
One scenario intentionally means the unperturbed nominal case (`theta = 1`),
while larger counts generate equiprobable joint preference scenarios. Only the
reference profile is uncertain; the disutility coefficient remains at baseline.

Each evaluation first solves every consumer's independent fixed-price LP once
to obtain its minimum objective. The optimistic and pessimistic methods then
minimize and maximize, respectively, community cost over schedules whose
individual objectives are within the configured `1e-6` DKK optimal-face
tolerance. Both enforce exact community import/export and feeder exceedance;
the pessimistic method also enforces exact absolute load deviation. Budget
balance and individual rationality are reported as outcomes, not added as
constraints. The independent method retains solver-selected individual
schedules as a comparison. Non-optimal community-response solves are reported
as failures; feasible incumbents are not labelled as proven optima. Scenario
results include solver status, runtime, objective, bound, and MIP gap.
Scenario and probability-weighted cost differences report independent minus
optimistic, pessimistic minus independent, and the full pessimistic-minus-
optimistic tie-breaking range.
The numerical face tolerance defaults to `1e-6` DKK and can be changed with
`--q3-optimal-face-tolerance`.

Each method writes `results.json`, `evaluation_metadata.json`, and
scenario-level, hourly, member, member-hourly, and summary CSV files under
`results/<community>/<day>/Q3/fixed_price/<experiment>/<response_method>/`.
The nominal `theta = 1` evaluation is saved separately under
`Q3/fixed_price/nominal/`. Existing independent result files are not
overwritten. The reusable evaluator in `src/analysis.py` performs no file I/O
and accepts any fixed price vector, including saved stochastic prices.

Evaluate saved deterministic and stochastic price vectors on the common
100-scenario out-of-sample set without rerunning the pricing models:

```bash
python main.py --q3-postprocess --day d1 --q3-response-mode both
```

Postprocessing writes distinct method subdirectories under
`results/<community>/<day>/Q3/postprocessing/`. IR is assessed against
Model I, with nominal individual cap shares fixed under realized preferences.
The optimistic and independent evaluations share the same 100 unseen draws
(seed 999). Pessimistic response is available for additional sensitivity.

#### Financially matched Q3 study

The report uses the fitted prices in the saved `Q3(2).zip` results
archive. Its SHA-256 is
`1e0f451bf9c722d20084e19b271f8c364b8e64916aa0685df689b54fc05bc9c6`.
Run the following from the repository root to verify the archived results
and reproduce the three matched-comparison figures from the saved replays.

```bash
archive='/path/to/Q3(2).zip'
out='results/base/d1/Q3/report_audit'
mkdir -p "$out"
python reproduction/q3_financial_audit.py --repository . --results-zip "$archive" \
  --output "$out/audit.json" --tables-directory "$out" --figure-directory "$out/figures"
python reproduction/q3_training_replay.py --repository . --results-zip "$archive" \
  --output "$out/training_replay.json"
```

| Output | Report use |
| --- | --- |
| `solver_priorities.csv` | Incumbents, bounds, gaps and logged warnings for both priorities |
| `fitted_performance.csv` | Cost and congestion on the fitted schedules for each training sample |
| `member_ir_frequencies.csv` | Per-member loss frequency against Model I on the 100 common test days |
| `common_ceiling_saved_candidates.csv` | Three saved five-scenario incumbents evaluated under each CVaR weight at the same feasible participation ceiling |
| `training_replay.json` | Fixed-price optimistic and independent replay on the five common training draws |
| `figures/` | Cost and congestion comparison, manager surplus, and member losses |

The audit compares each logged incumbent and bound to the fitted record. It
also checks each saved solution hash and both replay modes against regenerated
seed-999 reference profiles and Model I benchmarks. The common-ceiling output
re-scores the saved incumbents. Section 1.7 reproduces the separate seed-2026
diagnostic from the Q2 report price export.

To solve the fitted models again, use the commands below with an unrestricted
Gurobi license. The archived time-limited incumbents can differ from a fresh
solve. Use matched `.sol` or `.mst` checkpoints with `--q3-start` when available.

```bash
common=(--day d1 --q3-optimize --q3-seed 1 --q3-time-limit 300)
for n in 1 3 5 10; do
  python main.py "${common[@]}" --q3-soft-ir expected --q3-scenario-count "$n"
done
for weight in 0.5 1; do
  python main.py "${common[@]}" --q3-soft-ir expected --q3-scenario-count 5 \
    --q3-risk-weight "$weight" --q3-cvar-alpha 0.7
done
python main.py "${common[@]}" --q3-soft-ir scenario --q3-scenario-count 5
python main.py --day d1 --q3-postprocess --q3-response-mode both
python main.py --day d1 --q3-plots --q3-plot-scope report
```

The two priorities are total shortfall and system cost. Expected IR uses one
slack per household for its mean Model I cost difference. Scenario-wise IR
uses one slack per household that covers every training-day difference.
CVaR adds a weighted tail cost of total community cost at the second priority.
All cases retain the priced feeder cap and use the exact reduced follower KKT
formulation. The Q3 time limit is per optimization priority. Successful runs
save their prices, slack and bound at each priority, and solver status in
`Q3/stochastic/`. Use the bound to distinguish a certified minimum shortfall
from an incumbent ceiling and list the cost gap separately.

An existing expected-BB solution can be loaded with `--q3-start PATH.sol`
or `PATH.mst` and its matching JSON. The loader checks the training inputs and
file hash and initializes the Model I slacks. It can reuse a BB-only start for
CVaR and the scenario-wise variant. When revised fits are present,
postprocessing uses the nominal Model I soft-IR fit as its deterministic
baseline. Held-out manager deficits, IR outcomes and feeder exceedance are
measured on the realized schedules.

Generate the reusable fixed-price response figures from existing exports only
(no optimization or postprocessing run):

```bash
python main.py --q3-plots --q3-plot-scope fixed-price-responses --day d1 --q3-scenario-count 100 --q3-seed 2026
```

The command reads
`results/<community>/<day>/Q3/fixed_price/uncertain_N100_seed2026/` and writes
the four response figures under
`results/<community>/<day>/Q3/figures/fixed_price/uncertain_N100_seed2026/`,
each as PDF and 300-dpi PNG. The plots validate matching scenarios,
probabilities, and evaluation settings across response methods. Expected values
are probability-weighted; hourly percentile bands use empirical percentiles
for equal scenario weights and weighted inverse-CDF quantiles otherwise. The
default `--q3-plots` behavior remains the existing postprocessing figures;
`--q3-plot-scope all` generates both sets.

### 1.8 Question 3: Stochastic solution warm starts

Each Q3 stochastic optimization with a feasible incumbent saves the complete
Gurobi solution beside its JSON result as a same-stem `.sol` file. To warm-start
a chance-constrained run, first generate a risk-neutral solution and then run
the chance-constrained model with the same community, day, scenario count and
seed:

```bash
python main.py --q3-optimize --day d1 --q3-scenario-count 2 --q3-seed 1 --q3-risk-weight 0
python main.py --q3-optimize --day d1 --q3-scenario-count 2 --q3-seed 1 --q3-risk-weight 0 --q3-chance-epsilon 0.5
```

The program checks the scenario data fingerprint, model settings and solution
file hash before loading the risk-neutral `.sol` as a MIP start. Existing
solutions without this metadata are not reused; rerun the risk-neutral command
to create a verified start. The chance-run `.sol` and JSON use a `CC_...` name,
so they do not overwrite the `RN_...` baseline. Solver output is also captured
in a same-stem `.log` file. Check that log for `Loaded user MIP start with
objective` or `User MIP start produced solution with objective` to confirm that
Gurobi accepted a feasible incumbent; a loaded start may still be rejected if
it is infeasible for the chance-constrained model.

The `--q3-evaluate` and `--q3-optimize` commands save their evaluation metrics
and scenario-level results as JSON. They do not generate analysis figures.

## 2. Repository structure

The same division of responsibilities as Assignment 1 is used. Experiment
configurations and orchestration stay in `main.py`; `src/analysis.py` contains
post-processing. Contract variations return modified copies through
`with_contract` in `data_loader.py`. The reference diagnostic reuses the
existing R builder in `model.py`. No separate settlement, sensitivity or
reference-validation modules are needed.

`run_base_case` and `run_contract_sensitivity` are the experiment entry points.
`CONTRACT_STUDIES` declares the discount/cap grids and the input fields they
vary. The shared model and consumer constraints serve every experiment;
model variants are not copied. Physical/accounting checks, C <= I and cost
monotonicity checks run with the experiments; the tests additionally check
analytical small cases, dual signs, invalid data and exported accounting.

Sensitivity outputs are compact: one metrics table, one member-benefits
table and one metadata JSON per study, plus figures. Full base-case settlement
exports are retained. Older generated `runs/` directories are not deleted
when rerunning; the current study no longer creates them.

```
main.py                        CLI, named CONTRACT_STUDIES, base-case and sensitivity runners
src/
  data_loader.py               Read/validate CommunityData; with_contract creates copied input variations
  model.py                     Shared R/I/C optimization and reference optimal-face diagnostic
  analysis.py                  Metrics, settlement, consistency checks and CSV/JSON exports
  plotting.py                  Hourly comparisons, member gains and sensitivity figures
  scenario_generation.py       Question 3 preference scenarios (unchanged)
data/
  appliance_params.json        SHARED catalogue (Assignment 1 format): the loads FL_L1-FL_L4 (linear disutility 0.25-2.0 DKK/kWh), PV_01_S, BAT_01_S
  bus_params.json              SHARED connection point: day-1 prices and the grid tariffs (unchanged from Assignment 1)
  weekly_profiles.json         Seven days d1-d7 of prices, PV availability ratios and reference load factors
  params_community_base.json   The base-case community (16 members: 4 slopes x 4 asset classes) - the Assignment 1 case-file format (the only community shipped)
  dso_contract_params.json     The capacity limitation contract and the individual contracts of the benchmark model I
  preference_uncertainty_params.json   Question 3: uncertainty about the members' preference parameters
  community_base_case.png/.svg, setup_R.png/.svg, setup_I.png/.svg   Figures 1-3 of the assignment (reference, individual contracts, community contract; schematic)
  fig_q3_scenarios.png/.svg    Figure 4 of the assignment (how the scenarios of Question 3 are generated)
results/                       Written by your code (git-ignored)
requirements.txt, environment.yaml, .gitignore
```

No model code is shipped. Your Assignment 1 code base - the `FlexibleConsumerModel` built on `InputData`,
your scenario helpers and your plotting - is the natural starting point: every member of the community
*is* an Assignment 1 consumer, loaded into the same `InputData` class (Section 4). Build the community
models of the assignment (R, I, C, DP, ...) as one parametrized class with switches rather than as copies,
and the variations of the base case (Section 4.3) as named configurations.

## 3. How to use the code

**From a notebook or your own script** (run from the repository root):
```python
from src.data_loader import load_community
from src import scenario_generation as sg

com = load_community("base")                       # day d1
print(com.summary())
for m in com.members:                              # Assignment 1 InputData objects
    print(m.consumer_id, m.archetype, m.linear_disutility, m.min_daily_energy_kWh, m.pv_max_kW, m.battery_capacity_kWh)

cap   = com.contract.capacity_limit_kW             # 24 values, kW, at the connection point
beta  = com.contract.tariff_discount_ratio         # 0.75 in the base case
alpha = com.contract.penalty_DKK_per_kWh           # 10 in the base case
cap_i = com.contract.individual_capacity_limit_kW  # {consumer_id: 24 values}  (benchmark model I)

com_d4 = load_community("base", day="d4")          # another day of the week (prices, PV, reference profiles and cap)
com_nb = load_community("base")                    # a member-mix variation, built in code (Section 4.3): no batteries
for m in com_nb.members:
    for k in [k for k in vars(m) if k.startswith("battery_")]:
        setattr(m, k, None)

# Question 3: five joint scenarios with the members' reference profiles uncertain (the daily minimum follows); cL at its base value
app, par = com.raw["appliance_params"], com.raw["params"]
rules3 = sg.load_json("preference_uncertainty_params.json")
scenarios = sg.draw_preference_scenarios(app, par, rules3, n=5, seed=1)                  # quantities=("profile",) by default
# ... or tune the hyper-parameters per quantity and per member, draw, and merge yourself:
spec = sg.rules_to_spec(rules3, [c["consumer_id"] for c in par["consumers"]])
sg.set_rule(spec, "profile", None, n_scenarios=10, lo=0.9, hi=1.1, mean=1.0, kappa=4.0)  # all members
sg.set_rule(spec, "cL", "C4", n_scenarios=10, lo=0.6, hi=1.4, mean=1.0, kappa=2.0)       # one member; cL uncertain as a variation
scaling = sg.draw_scaling_scenarios(spec, seed=1)                 # {quantity: {consumer_id: array of theta}}
joint = sg.merge_scenarios(app, par, scaling, mode="aligned")     # joint scenarios with .index, .theta, .members

```

**Conventions.** The hourly resolution makes kW and kWh/h numerically interchangeable, as in Assignment 1.
`InputData` carries the *full* tariffs of `bus_params.json`; the discount of the contract is in
`ContractData.tariff_discount_ratio` and applies to the metered flows of the community (model C) or of the
member (model I) as the assignment defines them. The notation of the assignment follows Assignment 1
(price p_t, tariffs tau_imp / tau_exp, member variables q_imp, q_exp, l, g, battery p_ch, p_dis, s) with a
member index; the community's import and export at the connection point are P_imp_t and P_exp_t, the cap
is P_DSO_t (`capacity_limit_kW`).

## 4. Input data

All input data lives in `data/`, in the conventions of Assignment 1: every field name carries its unit
(`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`, `_DKK_per_kWh2`), ratios and capacity factors are
dimensionless fractions of the corresponding maximum, every time series is a list of 24 hourly values (hour 0
to 23), `null` means "not applicable", and a community file composes its members from the shared catalogue by
appliance ID. Section 4.1 describes how the members are built; Section 4.2 gives the structure of every file; Section 4.3 says how to build variations of the base case.

### 4.1 The members and the base case

**The members.** Every member is one Assignment 1 consumer with **one load model and an asset mix**:

* *Load* - the structure of the Assignment 1 load (Question 2), with the same parameters for every member except the slope of
  the disutility: a preferred hourly profile `reference_load[t]` = `max_load_KWh_per_hour` x `reference_load_capacity_factor[t]`
  (`max_load_KWh_per_hour` = 3 kWh/h is the connection capacity; 16.2 kWh/day on `d1`); a **maximum hourly deviation**
  `max_hourly_deviation_kWh` = 1 kWh from the reference, so that the hourly bounds are `load_lower_kWh[t]` = max(0, reference - 1)
  and `load_upper_kWh[t]` = min(3, reference + 1) (the loader computes them); a **linear** disutility c_L (DKK/kWh) on the
  absolute hourly deviation from the reference; and a minimum daily
  energy **equal to the daily reference energy**, E_min = sum_t reference_load[t] (16.2 kWh on `d1`; `min_total_energy_rule`
  in the catalogue, and the loader sets the value from the profile of the day loaded). Four slopes exist in the catalogue
  and every member has one of them:

  | Load | c_L (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

  The daily minimum fixes how much a member uses over the day; the slope fixes when; the deviation limit fixes how much can
  move in one hour, so that the stiffer classes are called only in the most congested hours. With a linear disutility a member keeps
  its reference in an hour as long as the price differs from its internal value of a kWh of daily need (the multiplier of
  the daily minimum) by less than c_L, and otherwise moves the hour's load to a bound; at a price exactly c_L away it is
  indifferent (its problem is a linear program). `InputData.slope_class` returns 1-4 (1 = most flexible).
* *Assets* - with or without a PV system (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh;
  `has_pv`) and with or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge/discharge, efficiencies 0.95, initial state of
  charge 50 %, end-of-day treatment your choice; `has_battery`). `InputData.archetype` combines slope class and assets:
  `"L1+PV+BAT"`, `"L3+PV"`, `"L4"` (no assets), ...

**Base case** (`params_community_base.json`, day `d1`): 16 small members, one per combination of a slope and an asset class;
the ID carries the slope index and the assets (`C3_PV` = `FL_L3` with a PV system and no battery):

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

48 kW of connected load, 24 kW of PV (8 systems), 8 batteries. The eight members without PV import their whole daily energy
(16.2 kWh on `d1`) and are what makes the exchange inside the community non-trivial; the low-slope members and the batteries
are where the community's flexibility comes from. `load_community("base")` returns the members in the order of the table, row by row.

Only this community is shipped. Variations of the member mix are built in code, or as your own community file (Section 4.3).

### 4.2 File structures

#### `appliance_params.json` - the shared catalogue (Assignment 1 format)

| Key | Type | Content |
|---|---|---|
| `description` | str | what the catalogue holds |
| `DERs[]` | list | `DER_id` (`PV_01_S`), `DER_type` (`"PV"`), `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | list | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `consumption_utility_DKK_per_kWh` (`null`), `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `quadratic_disutility_DKK_per_kWh2` (`null`), `min_total_energy_per_day_kWh` (16.17 = the daily reference energy of `d1`), `min_total_energy_rule` (the daily minimum equals the daily reference energy; the loader sets it per day), `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule` (text), `reference_load_capacity_factor[24]` (day `d1`), `reference_hourly_profile_ratio_next_day[24]` (day `d2`) |
| `storages[]` | list | `storage_id` (`BAT_01_S`), `storage_type`, `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The profiles in the catalogue are those of day `d1`; the loader replaces them by the profiles of the day you ask for.

#### `bus_params.json` - the connection point (unchanged from Assignment 1)

A list with one bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4),
`max_import_kW` / `max_export_kW` (`null`: the cap of the contract, not a physical limit, bounds the import),
`energy_price_DKK_per_kWh[24]` (day `d1`), `energy_price_next_day_DKK_per_kWh[24]` (day `d2`).

#### `weekly_profiles.json` - one week of daily profiles

| Key | Type | Content |
|---|---|---|
| `description`, `base_day` | str | `base_day` is `"d1"` |
| `days.<d>` for `d1` ... `d7` | dict | `name` (the day's story), `energy_price_DKK_per_kWh[24]`, `pv_hourly_profile_ratio[24]` (common to every PV system), `reference_load_capacity_factor[24]` (common to the four loads; the reference load is this factor x `max_load_KWh_per_hour`) |

`d1` and `d2` are the two days of Assignment 1; `d3`-`d7` are constructed from them. `load_community(..., day="d3")`
writes a day's profiles into the Assignment 1 fields; `scenario_generation.day_data` does the same on the raw
dictionaries, for your own loader. The "next day" of `d7` is `d1`.

#### `params_community_<name>.json` - a community (Assignment 1 case-file format)

| Key | Type | Content |
|---|---|---|
| `community_id`, `description` | str | |
| `consumers[]` | list of 16 | `consumer_id` (`C<k>`, `C<k>_PV`, `C<k>_B`, `C<k>_PVB`, k = 1..4), `connection_bus` (`"Bus1"` for every member: they share the meter), `list_appliances` (IDs from the catalogue: optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally `BAT_01_S`) |
| `hyperparameters` | `null` | |

One file is shipped (`base`, Section 4.1). You may add your own `params_community_<name>.json` in the same format and load it with `load_community("<name>")`.

#### `dso_contract_params.json` - the capacity limitation contract

| Key | Type | Content |
|---|---|---|
| `contract_id`, `description`, `connection_point_bus` | str | |
| `tariff_discount_ratio` | float | beta = 0.75: the contract holder pays (1 - beta) x the tariffs of `bus_params.json` on its metered import and export |
| `penalty_DKK_per_kWh` | float | alpha = 10: per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]` | list | the base cap: day `d1`, constant over the hours (9.4 kW) |
| `capacity_limit_rule` | str | cap = f x E / 24 in every hour (a feeder capacity), E = daily import of the reference model R on the day, f the energy factor; scale the constant to vary the tightness |
| `capacity_limit_daily_energy_factor` | float | f = 1.3 |
| `capacity_limit_daily_energy_kWh` | float | f x E on `d1` |
| `export_capacity_limit_kW` | `null` | no export cap |
| `capacity_limits_by_day_kW.<d>` | list | the cap of every day `d1`-`d7` (24 equal values) |
| `reference_model_R_by_day.<d>` | dict | `daily_import_kWh`, `peak_import_kW`, `cost_DKK`, `exceedance_kWh` of the reference model R (members alone, no contract) - to check your model R |
| `individual_contracts.rule` | str | model I: cap_{i,t} = share_i x cap_t, share_i proportional to the member's net import in R on the day |
| `individual_contracts.net_import_in_R_kWh_d1` | dict | consumer_id -> kWh |
| `individual_contracts.share`, `.share_by_day.<d>` | dict | consumer_id -> share (day `d1`; every day) |
| `individual_contracts.individual_capacity_limit_kW_d1` | dict | consumer_id -> 24 values |
| `individual_contracts.alternative_split_rules` | dict | `capacity` (rule text, `max_import_capacity_kW` and `share` per member), `peak`, `energy_gross`, `hourly` (rule texts) |

The shares of the file are those of the base community; for a member-mix variant R changes, so the loader falls back on
the capacity rule (`ContractData.share_rule == "capacity"`) - recompute the net-import shares with your own model R if
you keep the base rule.

#### `preference_uncertainty_params.json` - Question 3

The reference profile of every load is uncertain (the base study), and its disutility slope can be made uncertain as a variation. Each
uncertain quantity is driven by **one scaling parameter theta** per member, drawn from a scaled Beta distribution:

    theta ~ lo + (hi - lo) x Beta(a, b),    a = kappa (mean - lo) / (hi - lo),    b = kappa - a

- `lo`, `hi`: hard bounds, never violated (no clipping);
- `mean`: where the scenarios are centred (1 = the base case; another value shifts them);
- `kappa`: concentration, i.e. how uncertain: Var theta = (hi - lo)^2 mu (1 - mu) / (kappa + 1) with mu = (mean - lo)/(hi - lo);
  kappa -> infinity is deterministic, kappa = 2 with the mean at the midpoint is Uniform(lo, hi), kappa < 2 is U-shaped.
  The code computes a and b (`BetaRule.ab`); check them when you tune - a or b below 1 piles density at a bound;
- `n_scenarios`: 1 means the quantity is not uncertain in the experiment (its single scenario is the base value, theta = 1).

| Key | Quantity | Rule | Defaults (base = Uniform) |
|---|---|---|---|
| `quantities.profile` | `reference_load_capacity_factor` rho_t | rho_t ^ theta, one theta per member for all hours (keeps 0 and 1 fixed, stays in [0, 1]); the daily minimum follows: `min_total_energy_per_day_kWh` = max_load x sum_t rho_t^theta in every scenario | 5 scenarios, [0.8, 1.2], mean 1, kappa 2 |
| `quantities.cL` | `linear_disutility_DKK_per_kWh` | value x theta (a variation: not uncertain in the base study) | 1 scenario; when uncertain [0.6, 1.4], mean 1, kappa 2 |
| `daily_minimum_rule` | the rule above, in words | | |
| `per_consumer` | overrides `{quantity: {consumer_id: {...}}}` of any hyper-parameter | | empty |
| `merging` | how independent draws become joint scenarios: joint scenario s takes scenario s of every uncertain (quantity, member) pair (`aligned`; the code also offers `random` and `product`) | | `aligned` |
| `scenarios` | in-sample sizes to study, out-of-sample size, seed policy | | 5 and 10, 100 |

Code (`src/scenario_generation.py`): `rules_to_spec(rules, consumer_ids)` -> `{quantity: {consumer_id: BetaRule}}`;
`set_rule(spec, quantity, consumer_id or None, **hyper-parameters)`; `draw_scaling_scenarios(spec, seed)` -> independent
scenarios of theta per quantity and per member (each pair has its own random stream, so changing one pair's `n_scenarios`
does not change the others' draws); `merge_scenarios(app, community, scaling, mode="aligned")` -> joint scenarios,
each with `index[(quantity, consumer_id)]` (which independent scenario it took), `theta[quantity][consumer_id]` and
`members[consumer_id] -> {appliance_id: scaled appliance dict}`; `draw_preference_scenarios(app, community, rules, n, seed,
quantities)` does the three steps in one call with the file's hyper-parameters; `expected_preference_scenario` is the
baseline (theta = 1 everywhere).

#### Figures

`community_base_case.png/.svg`, `setup_R.png/.svg`, `setup_I.png/.svg`: Figures 1-3 of the assignment (schematic); `fig_q3_scenarios` (.png/.svg): Figure 4, the scenario generation of Question 3.

### 4.3 Variations of the base case

Every sensitivity analysis is a variation of the base case, built *in code* from the loaded objects. The data files are
never edited, so that base-case results are on the data as provided and comparable across groups. Table 11 of the
assignment gives the same list with the rules that keep a variation consistent.

| Dimension | What to change | Rules |
|---|---|---|
| a) Member mix | After `load_community("base")`, edit `com.members`: drop or duplicate `InputData` objects (new `consumer_id` for a copy); change the load slope `linear_disutility` (0.25 to 2.0); remove a PV system (`pv_max_kW = 0`, `pv_available` zero) or a battery (`battery_*` = `None`), or add them with the catalogue values. Or write your own `params_community_<name>.json` (Section 4.2) and load it by name. | One connection point. Recompute the reference import `E^R`, the cap (`f x E^R`, same profile shape) and the shares `kappa_i` from your own model R for the new mix: the loader's shares for a non-base community (`share_rule = "capacity"`) are a placeholder. Name the mix and state what changed. Not required by any question. |
| b) Daily conditions | `load_community("base", day="d3")`, `d1`-`d7`: prices, PV availability, reference profiles and daily minimum, and the cap of that day, all together. | Never combine the prices of one day with the PV or the cap of another. `d1` and `d2` are the Assignment 1 days. |
| c) Contract | `com.contract.tariff_discount_ratio` (beta), `.penalty_DKK_per_kWh` (alpha), `.export_capacity_limit_kW`. Cap tightness: multiply `.capacity_limit_kW` by `f'/1.3`; a time-varying cap profile is a variation of your own. Split rule of the individual contracts: recompute `.share` from your model R with another rule of `dso_contract_params.json / individual_contracts / alternative_split_rules` (peak, gross energy, hourly, capacity) and `.individual_capacity_limit_kW = kappa_i x cap`. | Shares sum to one. Compare I and C under the same contract. Name the benchmark by its split rule. |
| d) Members' parameters | On each `InputData`: `linear_disutility` (one factor for all members keeps the ordering of the slopes); `max_hourly_deviation_kWh` (recompute `load_lower_kWh` / `load_upper_kWh`); `min_daily_energy_kWh` as a ratio of `reference_load.sum()`; `pv_max_kW` (rescale `pv_available`); `battery_capacity_kWh` (scale `battery_max_charge_kW` / `battery_max_discharge_kW` with it). | Keep `reference_load <= load_max_kWh`. A daily minimum above the reference energy forces consumption beyond the preferred profile: say so if intended. Change the same parameter for all members unless heterogeneity is the point. |
| e) Model variations | Switches of your model class (battery end-of-day; cap as hard constraint or penalty; Question 2 objective, requirements, hard or soft, price bound and regularization; Question 3 cap treatment, requirements per scenario or in expectation, risk measure). | One switch at a time, on the same data. Name the variant with a superscript. |
| f) Uncertainty, Question 3 | `sg.set_rule(spec, quantity, consumer_id, n_scenarios=..., lo=..., hi=..., mean=..., kappa=...)` for `"profile"` (the base study) or `"cL"` (the disutility slope uncertain instead, or as well); in-sample `N`, out-of-sample size, seeds. | Same out-of-sample set and common random numbers across the models compared. Seeds reported. |

Write each variation as a small function that returns a modified copy (`with_discount(com, 0.25)`, `without_batteries(com)`),
so that every variant is reproducible from a name and a value, and run your model class over the variants as named
configurations with outputs saved under `results/`. If you add appliances, communities or scenarios, follow the same
file structures and document them here (file, fields, units, seeds).

## 5. What is expected of your code

As in Assignment 1: keep data loading, model building, solving and plotting separate; document every function you add
(a short docstring with inputs, outputs and units); make each experiment of the report runnable with a single command
and save its outputs under `results/`; fix and report the seeds of every scenario set; and commit regularly with
meaningful messages - the git history is also a record of everyone's contribution. The graders should be able to open
the code, follow this README, and reproduce every number and figure of the report.
# Q2 cap study and response nonuniqueness

Use the same model and input data to compare cap-only DP, BB and BB+IR:

```bash
python main.py --model DP --day d1 --sensitivity cap --cap-factors 1 1.3 2.5 6 --dp-time-limit 300
```

The runner solves R once and I/C at each contract. It verifies C's supporting
prices against independent follower LPs before using them as a cap-only witness.
The C objective is a lower bound, so a supported C schedule certifies the
cap-only optimum without a redundant MILP. These are constructive certificates,
not fabricated solver statuses. If a witness already meets BB and IR it is
retained; otherwise a time-limited Gurobi MILP searches for the missing variant.
If C exceeds the sum of Model I costs, exact BB plus IR is impossible by aggregate
affordability, and the hard-IR search is skipped with that certificate.

Outputs are in `results/base/d1/DP/cap_study`: a strict JSON study, comparison CSV,
matched case JSONs, plots, and the base-price follower exchange-range CSV.
Each returned pricing schedule is checked physically and against independently
solved follower optima. Indifference uses an objective tolerance of 1e-7 DKK and
a quantity threshold of 1e-4 kW; different schedules alone do not identify ties.
The range plot shows per-hour possibilities, not one schedule reaching every
endpoint simultaneously. The selected duals and schedules may change between
solvers or optimal solutions; aggregate optimal costs need not change.

Keep `PROVEN_INFEASIBLE`, `UNRESOLVED`, `FEASIBLE_INCUMBENT` and
`OPTIMAL_CERTIFICATE` distinct. Missing candidates are exported as null, never
zero. A positive soft-IR incumbent is an upper bound on the required relaxation,
not a hard-IR solution. Existing soft-IR diagnostics remain separate:

```bash
python main.py --model DP --day d1 --budget-balance --individual-rationality --ir-slack-check --bb-warm-start
python -m unittest discover -s tests -p test_dp_analysis.py -q
```

The study requires an unrestricted/academic Gurobi licence. No new `src` modules
or alternative production solver have been introduced.

## Q2 report tables and figures

Run this command from the repository root with the archived `Q3(2).zip`
supplied with the submission:

```bash
python reproduction/q2_review.py --results-zip '/path/to/Q3(2).zip'
```

The script uses the existing models. HiGHS, as bundled with SciPy 1.17.0, selects a Model C
dispatch at each of the seven report cap factors, and Gurobi solves the
individual LPs that verify its supporting-price ranges. The ranges and the
minimum participation losses are specific to those selected dispatches.
The script replays the saved base BB prices and a feasible tighter-cap BB
witness from `reproduction/q2_bb_checkpoint.json`. It reads the nominal
soft-IR fit and dispatch from the Q3 archive and checks the solution hash.
Use `q2_fixed_dispatch.csv`, `q2_base_comparison.csv`, and the figures
`q2_matched_price_dispatch`, `member_gains`, and `response_ranges` under
`results/base/d1/DP/report_fixed_dispatch/`. That folder's `cap_only.json` supplies the
exact supporting prices for the seed-2026 diagnostic.

To plot a separate run of the earlier cap sweep and warm-start diagnostic:

```bash
python main.py --day d1 --report-plots
```

This reads the matched base-case JSONs in `DP/cap_study/f_1.3`, the cap-study ledger,
and `DP/diagnostics/bb_ir_I_delta_0/diagnosis.json` plus `ir_slack_best.sol` under
`results/base/d1`. It validates the checkpoint's physical schedules, actual bills,
outside options and budget against the recorded diagnosis. Day/cap/tariff
mismatches are rejected. Missing required inputs must be generated first.

Outputs are in `results/base/d1/DP/report`:

- `hourly_prices_imports.pdf/png`: aligned posted prices and signed net exchange;
  negative net imports are exports. Curves are steps over one-hour intervals.
- `member_gains.pdf/png`: four disutility-class panels with common scales and
  asset order Load, PV, BAT, PV+BAT. Gains are relative to Model I.
- `cap_study.pdf/png`: discrete sampled cap cases; filled markers are certified
  optima, open markers are incumbents. Vertical intervals are solver lower-to-upper
  bounds, not statistical error bars. The status row distinguishes impossible
  and unresolved hard IR. Peak markers describe the same selected candidates.
- `appendix/response_ranges.pdf/png` and a price/dispatch comparison for the first
  tested higher-cap optimal BB+IR case, if present.
- `selected_runs.json` with source hashes, `base_comparison.csv`, and generated
  `base_comparison.tex` / `cap_comparison.tex` table bodies. These keep the report
  tied to the same runs as its figures.

The soft-IR slack bound is kept separate from community-cost bounds. The figures
do not turn a time-limited candidate into a proven optimum or positive soft-IR
loss into an infeasibility proof. Diagnostic checkpoint inputs are not modified.
Use the exported PDFs in the report and copy the table bodies alongside them.

## Figure style for the report

Figures have no descriptive titles or in-figure explanatory footnotes. Keep
axis labels, units, legends and data annotations; explain the figure in its
LaTeX caption. Multi-panel figures have only letter markers (a), (b), and so on
in reading order. Member-gain panels follow ascending disutility classes; the
base-case captions identify (a)--(d) as L1--L4.

The grey patch in the Q2 price legend is labelled `External export-to-import
band`. Its dotted lower edge is external net export revenue,
`p - (1-beta)*export_tariff`; its dashed upper edge is external import cost,
`p + (1-beta)*import_tariff`, before cap-exceedance penalties. The band is an
external trading-price reference. The posted-price upper bound also includes
the exceedance penalty.

These rules apply to all plotting functions, including Q1 sensitivity and
settlement diagnostics. Regenerate the relevant experiment with the commands
above; `python main.py --day d1 --report-plots` regenerates the Q2 figures from
saved results.

## Consistent figure typography

All report plots use Figure 5's approved font roles: 9 pt axis labels, 8 pt
tick labels and legends, and 10 pt panel letters, in DejaVu Sans. Data
annotations and status-table entries use 8 pt. Every PDF has the same physical
width of 476.4 PDF points. Include each report figure at `0.9\textwidth` so
LaTeX applies the same scale to its text. The common export helper retains
these sizes and checks that content fits instead of silently clipping it.

Q1 now uses the same style and export helper as Q2. Descriptive titles remain
in the LaTeX captions. No model, objective, contract or solver setting changes.
