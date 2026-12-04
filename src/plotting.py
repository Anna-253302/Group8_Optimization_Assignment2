"""Plotting functions for Assignment 2."""

from pathlib import Path
from functools import wraps
import csv
import json
from collections.abc import Mapping

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox


DP_COLORS = {'cap_only':'#0072B2', 'BB':'#E69F00', 'soft_IR':'#CC79A7', 'BB_IR':'#009E73'}
DP_LABELS = {'cap_only':'C-supported DP', 'BB':'BB', 'soft_IR':'Soft IR', 'BB_IR':'BB+IR'}
REPORT_STYLE = {'font.family':'DejaVu Sans', 'font.size':9, 'axes.labelsize':9, 'axes.titlesize':10,
                'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8,
                'axes.spines.top':False, 'axes.spines.right':False,
                'pdf.fonttype':42, 'ps.fonttype':42}
# Figure 5's approved PDF width. All report PDFs use this width so inclusion at
# the same LaTeX width also gives the same printed label/tick/legend sizes.
REPORT_EXPORT_WIDTH_IN = 476.4 / 72
Q3_RESPONSE_ORDER = ('optimistic', 'independent', 'pessimistic')
Q3_RESPONSE_LABELS = {
    'optimistic': 'Optimistic',
    'independent': 'Independent',
    'pessimistic': 'Pessimistic',
}
Q3_RESPONSE_COLORS = {
    'optimistic': '#0072B2',
    'independent': '#E69F00',
    'pessimistic': '#009E73',
}
Q3_COST_COMPONENTS = (
    ('energy_market_DKK', 'Electricity market cost'),
    ('grid_tariffs_DKK', 'Grid tariffs'),
    ('pv_production_DKK', 'PV production cost'),
    ('disutility_DKK', 'Disutility'),
    ('congestion_penalty_DKK', 'Congestion penalty'),
)


def _report_style(function):
    """Apply Figure 5's font roles independently of the caller's rc settings."""
    @wraps(function)
    def styled(*args,**kwargs):
        with plt.rc_context(REPORT_STYLE):
            return function(*args,**kwargs)
    return styled


def _label_panels(axes):
    """Add letters in reading order; descriptions belong in LaTeX captions."""
    for index,ax in enumerate(np.asarray(axes,dtype=object).ravel()):
        ax.text(0,1.025,f'({chr(ord("a")+index)})',transform=ax.transAxes,
                ha='left',va='bottom',fontsize=10,fontweight='bold')


def _dp_key(label):
    text = label.lower()
    if 'soft' in text:return 'soft_IR'
    if text in ('bb_ir','bb+ir'):return 'BB_IR'
    if text.startswith('bb'):return 'BB'
    return 'cap_only'


def _save_report_figure(fig, output_dir, stem, *, dpi=220):
    """Export with fixed physical width; fonts retain Figure 5's printed size."""
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    tight=fig.get_tightbbox(fig.canvas.get_renderer())
    if tight.width>REPORT_EXPORT_WIDTH_IN+1e-6:
        raise ValueError(f'{stem}: figure content exceeds the common export width')
    center=(tight.x0+tight.x1)/2
    bounds=Bbox.from_extents(center-REPORT_EXPORT_WIDTH_IN/2,tight.y0-.1,
                            center+REPORT_EXPORT_WIDTH_IN/2,tight.y1+.1)
    for ext in ('pdf','png'):
        fig.savefig(folder/f'{stem}.{ext}',dpi=dpi,bbox_inches=bounds,pad_inches=0)
    plt.close(fig)


def plot_dp_price_dispatch(cases, output_dir, *, stem='hourly_prices_imports'):
    """Aligned hourly prices [DKK/kWh] and imports [kW], from matched case JSONs."""
    with plt.rc_context(REPORT_STYLE):
        fig,axes=plt.subplots(2,1,figsize=(6.5,4.5),sharex=True,layout='constrained')
        first=next(iter(cases.values()))['hourly'];hours=np.array([r['hour'] for r in first])
        edges=np.r_[hours-.5,hours[-1]+.5]
        buy=np.array([r['discounted_import_price_DKK_per_kWh'] for r in first])
        sell=np.array([r['discounted_export_price_DKK_per_kWh'] for r in first])
        axes[0].stairs(buy,edges,color='#777777',linestyle='--',lw=.85,baseline=None)
        axes[0].stairs(sell,edges,color='#777777',linestyle=':',lw=.85,baseline=None)
        axes[0].fill_between(edges,np.r_[sell,sell[-1]],np.r_[buy,buy[-1]],step='post',
                             color='#777777',alpha=.18,label='External export-to-import band')
        for name,data in cases.items():
            rows=data['hourly'];key=_dp_key(name)
            if [r['hour'] for r in rows]!=hours.tolist():raise ValueError('Case hours differ')
            label=DP_LABELS[key]
            for ax,field in [(axes[0],'dp_internal_price_DKK_per_kWh'),(axes[1],'dp_import_kW')]:
                values=np.array([r[field]-(r['dp_export_kW'] if field=='dp_import_kW' else 0.) for r in rows],dtype=float)
                if not np.all(np.isfinite(values)):raise ValueError('Nonfinite plot values')
                ax.stairs(values,edges,color=DP_COLORS[key],lw=1.5,baseline=None,
                          linestyle={'cap_only':'-','BB':'--','soft_IR':'-.','BB_IR':'--'}[key],label=label)
        axes[1].stairs([r['cap_kW'] for r in first],edges,color='#555555',ls='--',lw=1,baseline=None,label='Contract cap')
        axes[0].set(ylabel='Posted price [DKK/kWh]')
        axes[1].set(ylabel='Net import [kW]',xlabel='Hour')
        _label_panels(axes)
        for ax in axes:
            ax.grid(axis='y',alpha=.17);ax.set_xlim(edges[0],edges[-1])
        axes[1].set_xticks([1,4,8,12,16,20,24])
        axes[0].legend(loc='upper left',ncol=2,fontsize=8)
        axes[1].legend(loc='lower left',ncol=2,fontsize=8)
        _save_report_figure(fig,output_dir,stem)


def plot_dp_contract_study(rows, output_dir):
    """Discrete cap cases, solver-bound intervals and all variants' import peaks.

    Horizontal offsets separate coincident outcomes. Filled markers are certified
    optima; open markers are incumbents. Error bars show solver bounds, not
    statistical confidence intervals. Unknown outcomes are shown in the status row.
    """
    from matplotlib.lines import Line2D
    factors=sorted({r['cap_factor'] for r in rows});x=np.arange(len(factors))
    with plt.rc_context(REPORT_STYLE):
        fig=plt.figure(figsize=(6.5,3.9),layout='constrained')
        grid=fig.add_gridspec(2,2,height_ratios=[1,.22])
        axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])]
        statuses=fig.add_subplot(grid[1,:]);statuses.axis('off')
        offset={'cap_only':-.13,'BB':0.,'BB_IR':.13}
        marker={'cap_only':'o','BB':'s','BB_IR':'D'}
        for variant in ['cap_only','BB','BB_IR']:
            for i,factor in enumerate(factors):
                r=next(v for v in rows if v['variant']==variant and v['cap_factor']==factor)
                if r['community_cost_DKK'] is None:continue
                color=DP_COLORS[variant];cert=bool(r['optimality_certified'])
                for ax,key in [(axes[0],'community_cost_DKK'),(axes[1],'peak_import_kW')]:
                    ax.plot(i+offset[variant],r[key],marker=marker[variant],ms=5,
                            mfc=color if cert else 'white',mec=color,mew=1.1,linestyle='none',zorder=4)
                bound=r.get('lower_bound_DKK')
                if not cert and bound is not None:
                    axes[0].errorbar(i+offset[variant],r['community_cost_DKK'],
                         yerr=[[max(0.,r['community_cost_DKK']-bound)],[0]],
                         color=color,capsize=3,lw=1,zorder=2)
        ref=next(r['R_cost_DKK'] for r in rows if r['R_cost_DKK'] is not None)
        axes[0].axhline(ref,color='#777777',ls='--',lw=.9)
        cap=[next(r['cap_kW'] for r in rows if r['cap_factor']==f) for f in factors]
        axes[1].plot(x,cap,color='#777777',ls='--',lw=.9)
        for ax in axes:
            ax.set_xticks(x,[f'{f:g}' for f in factors]);ax.set_xlabel('Contract case (cap factor f)')
            ax.grid(axis='y',alpha=.17);ax.set_xlim(-.45,len(factors)-.55)
        axes[0].set(ylabel='Community cost [DKK/day]')
        axes[1].set(ylabel='Community-meter import [kW]')
        _label_panels(axes)
        handles=[Line2D([],[],marker=marker[k],ls='',color=DP_COLORS[k],label=DP_LABELS[k]) for k in marker]
        handles += [Line2D([],[],color='#777777',ls='--',label='R cost / contract cap')]
        axes[1].legend(handles=handles,loc='upper left',fontsize=8)
        names={'PROVEN_INFEASIBLE':'Impossible','UNRESOLVED':'Unresolved',
               'OPTIMAL_CERTIFICATE':'Optimal','FEASIBLE_INCUMBENT':'Incumbent'}
        labels=[names[next(r['outcome'] for r in rows if r['cap_factor']==f and r['variant']=='BB_IR')] for f in factors]
        benchmark = next((r['ir_benchmark'] for r in rows if r.get('ir_benchmark')), 'R')
        table=statuses.table(cellText=[[f'Hard IR vs {benchmark}',*labels]],
                             colLabels=['Cap factor f',*[f'{f:g}' for f in factors]],loc='center',cellLoc='center')
        table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.12)
        for cell in table.get_celld().values():cell.set_linewidth(.35);cell.set_edgecolor('#aaaaaa')
        _save_report_figure(fig,output_dir,'cap_study')


def plot_dp_member_comparison(analyses, output_dir):
    """Daily gains against Model I by disutility class and asset type."""
    first=next(iter(analyses.values()))['members']
    ids={r['consumer_id'] for r in first};classes=sorted({r['slope_class'] for r in first})
    with plt.rc_context(REPORT_STYLE):
        fig,axes=plt.subplots((len(classes)+1)//2,2,figsize=(6.5,4.5),sharey=True,squeeze=False)
        for ax,slope in zip(axes.flat,classes):
            members=sorted([r for r in first if r['slope_class']==slope],key=lambda r:(r['has_pv'],r['has_battery']))
            # Load, PV, battery, PV+battery: the same order as the Q1 discussion.
            members=sorted(members,key=lambda r:2*int(r['has_battery'])+int(r['has_pv']))
            labels=[('PV+BAT' if r['has_battery'] and r['has_pv'] else 'BAT' if r['has_battery'] else 'PV' if r['has_pv'] else 'Load') for r in members]
            x=np.arange(len(members));width=.8/len(analyses)
            for j,(name,data) in enumerate(analyses.items()):
                own={r['consumer_id']:r for r in data['members']}
                if set(own)!=ids:raise ValueError('Selected runs must contain the same members')
                key=_dp_key(name)
                ax.bar(x-.4+(j+.5)*width,[own[m['consumer_id']]['gain_vs_I_DKK'] for m in members],
                       width=width,color=DP_COLORS[key],label=DP_LABELS[key])
            ax.axhline(0,color='#444444',lw=.9);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
            ax.set_xticks(x,labels)
            if ax in axes[:,0]:ax.set_ylabel('Gain vs I [DKK/day]')
        for ax in list(axes.flat)[len(classes):]:ax.set_visible(False)
        _label_panels(list(axes.flat)[:len(classes)])
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=len(analyses),frameon=False)
        fig.tight_layout(rect=(0,0,1,.92))
        _save_report_figure(fig,output_dir,'member_gains')


def plot_dp_response_ranges(ranges, hourly, output_dir):
    """Per-hour epsilon-optimal net-exchange envelope; not one daily schedule."""
    def total(key,h):return sum(float(r[key]) for r in ranges if int(r['hour'])==h)
    hours=np.array([int(r['hour']) for r in hourly]);edges=np.r_[hours-.5,hours[-1]+.5]
    lower=[total('minimum_net_import_kW',h) for h in hours]
    upper=[total('maximum_net_import_kW',h) for h in hours]
    with plt.rc_context(REPORT_STYLE):
        fig,ax=plt.subplots(figsize=(6.5,2.85),layout='constrained')
        ax.fill_between(edges,np.r_[lower,lower[-1]],np.r_[upper,upper[-1]],step='post',
                        color='#c7e2ef',label='Per-hour response range')
        ax.stairs([r['dp_import_kW']-r['dp_export_kW'] for r in hourly],edges,
                  color=DP_COLORS['cap_only'],lw=1.4,baseline=None,label='Selected C-supported net import')
        ax.stairs([r['cap_kW'] for r in hourly],edges,color='#555555',ls='--',lw=.9,baseline=None,label='Contract cap')
        ax.set(xlabel='Hour',ylabel='Net import [kW]',xlim=(edges[0],edges[-1]))
        ax.set_xticks([1,4,8,12,16,20,24])
        ax.legend(fontsize=8,ncol=2,loc='lower left',bbox_to_anchor=(0,1.02),borderaxespad=0)
        ax.grid(axis='y',alpha=.17)
        _save_report_figure(fig,output_dir,'response_ranges')


@_report_style
def plot_feeder_import(
    community,
    results,
    output_dir,
):
    """
    Compare hourly metered feeder imports against the DSO capacity limit.

    Parameters
    ----------
    community:
        CommunityData object containing the DSO capacity limit.

    results:
        Dictionary mapping model names to optimization results.
        Example: {"R": results_R, "I": results_I}

    output_dir:
        Directory where figures are saved.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    capacity = np.asarray(
        community.contract.capacity_limit_kW,
        dtype=float,
    )

    hours = np.arange(1, len(capacity) + 1)

    fig, ax = plt.subplots(figsize=(6.5, 3.25))

    for model_name, model_results in results.items():

        if model_name in {"C", "DP"}:

            # Community-meter import after internal netting
            feeder_import = np.asarray(
                model_results.community_import_kW,
                dtype=float,
            )

        else:

            # R and I: sum of individual gross imports
            feeder_import = np.sum(
                [
                    r.import_kW
                    for r in model_results.values()
                ],
                axis=0,
            )

        # A dashed DP curve keeps C visible when their selected imports coincide.
        style = dict(color="#9467bd", linestyle="--") if model_name == "DP" else {}
        ax.step(
            hours,
            feeder_import,
            where="mid",
            linewidth=2,
            label=f"Model {model_name}",
            **style,
        )
        
    # DSO capacity limit
    ax.step(
        hours,
        capacity,
        where="mid",
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="DSO capacity limit",
    )

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Feeder import [kW]")

    ax.set_xticks(hours)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    _save_report_figure(fig,output_dir,'feeder_import')


@_report_style
def plot_settlement(result, output_dir):
    """Plot Q1 hourly prices (DKK/kWh) and daily member gains (DKK).

    Each benefit panel contains one slope class and four asset classes. Positive
    bars mean a member gains from C's dual settlement against the named model.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hours = np.array([row["hour"] for row in result.hourly])
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    series = [
        ("day_ahead_price_DKK_per_kWh", "Day-ahead", "#777777", ":"),
        ("discounted_import_price_DKK_per_kWh", "Discounted import", "#1f77b4", "--"),
        ("discounted_export_price_DKK_per_kWh", "Discounted export", "#ff7f0e", "--"),
        ("internal_price_DKK_per_kWh", "Internal settlement", "#2ca02c", "-"),
    ]
    for key, label, colour, style in series:
        ax.step(hours, [row[key] for row in result.hourly], where="mid",
                label=label, color=colour, linestyle=style, linewidth=1.8)
    first_binding = True
    for row in result.hourly:
        if row["import_kW"] >= row["cap_kW"] - result.summary["tolerance"]:
            ax.axvspan(row["hour"] - 0.5, row["hour"] + 0.5, color="#2ca02c", alpha=0.08,
                       label="Cap binding or exceeded" if first_binding else None)
            first_binding = False
    ax.set(xlabel="Hour of day", ylabel="Price [DKK/kWh]", xlim=(0.5, len(hours) + 0.5))
    ax.set_xticks(hours)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    _save_report_figure(fig,output_dir,'settlement_prices')

    _plot_member_gains(result.members, output_dir, stem="settlement_member_gains")


@_report_style
def _plot_member_gains(members, output_dir, *, stem, show_assets=False):
    """Daily gains in lettered panels, with disutility classes in sorted order."""
    classes = sorted({row["slope_class"] for row in members})
    ncols = min(2, len(classes))
    nrows = (len(classes) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5, 1.9 * nrows), sharey=True, squeeze=False)
    for ax, slope in zip(axes.flat, classes):
        rows = [row for row in members if row["slope_class"] == slope]
        x = np.arange(len(rows))
        ax.bar(x - 0.18, [row["gain_vs_R_DKK"] for row in rows], width=0.36,
               label="Gain vs R", color="#1f77b4")
        ax.bar(x + 0.18, [row["gain_vs_I_DKK"] for row in rows], width=0.36,
               label="Gain vs I", color="#ff7f0e")
        ax.axhline(0, color="black", linewidth=0.8)
        labels = [row['consumer_id'] for row in rows]
        if show_assets:
            labels = [row['consumer_id'] + '\nLoad' + ('+PV' if row['has_pv'] else '')
                      + ('+BAT' if row['has_battery'] else '') for row in rows]
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylabel("Member gain [DKK/day]")
        ax.grid(axis="y", alpha=0.25)
    for ax in list(axes.flat)[len(classes):]:
        ax.set_visible(False)
    _label_panels(list(axes.flat)[:len(classes)])
    axes[0, 0].legend()
    fig.tight_layout()
    _save_report_figure(fig,output_dir,stem)


@_report_style
def plot_contract_sensitivity(rows, output_dir, dimension, base_value, member_count, thresholds=None):
    """Plot contract costs/exceedance and settlement outcomes against beta or f."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label = "Tariff discount beta" if dimension == "discount" else "Cap-energy factor f"
    colors = {"R": "#1f77b4", "I": "#ff7f0e", "C": "#2ca02c"}
    by_model = {kind: sorted([row for row in rows if row["model"] == kind],
                             key=lambda row: row["parameter_value"]) for kind in colors}
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 7), sharex=True)
    for kind, records in by_model.items():
        x = [r["parameter_value"] for r in records]
        axes[0].plot(x, [r["total_objective_DKK"] for r in records], color=colors[kind],
                     label=kind, linewidth=2, linestyle="--" if kind == "R" else "-")
        axes[1].plot(x, [r["aggregate_metered_exceedance_kWh"] for r in records],
                     color=colors[kind], linewidth=2, linestyle="--" if kind == "R" else "-")
        axes[2].plot(x, [r["metered_peak_import_kW"] for r in records], label=kind,
                     color=colors[kind], linewidth=2, linestyle="--" if kind == "R" else "-")
    axes[0].set_ylabel("Community dispatch cost [DKK/day]")
    axes[1].set_ylabel("Aggregate metered exceedance\n[kWh/day]")
    axes[2].set_ylabel("Peak metered import [kW]")
    axes[2].set_xlabel(label)
    axes[2].plot([r["parameter_value"] for r in by_model["C"]],
                 [r["cap_max_kW"] for r in by_model["C"]], color="black", linestyle="-.",
                 label="Max hourly cap", linewidth=1)
    axes[2].legend(ncol=4, fontsize=8)
    _label_panels(axes)
    if thresholds:
        reference_cost = by_model["R"][0]["total_objective_DKK"]
        for kind in ("I", "C"):
            for bracket in thresholds[kind]["break_even_brackets"]:
                low, high = bracket["lower"], bracket["upper"]
                middle = (low + high) / 2
                axes[0].scatter([middle], [reference_cost], color=colors[kind], s=25, zorder=5)
                axes[0].annotate(f"{kind} break-even\n[{low:.3f}, {high:.3f}]",
                                 xy=(middle, reference_cost), xytext=(100, 50) if kind == "I" else (20, 20),
                                 textcoords="offset points", fontsize=8, color=colors[kind],
                                 bbox=dict(facecolor="white", edgecolor="none", alpha=.85),
                                 arrowprops=dict(arrowstyle="-", color=colors[kind]))
    for ax in axes:
        ax.axvline(base_value, color="#777777", linestyle=":", label="Base contract")
        ax.grid(alpha=.25)
    axes[0].legend(ncol=4)
    fig.tight_layout()
    _save_report_figure(fig,output_dir,'costs_and_exceedance')

    records = by_model["C"]
    x = [r["parameter_value"] for r in records]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.5), sharex=True)
    axes[0].plot(x, [r["manager_surplus_DKK"] for r in records], color=colors["C"], linewidth=2)
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_ylabel("Manager surplus [DKK/day]")
    for kind in ("R", "I"):
        axes[1].plot(x, [r[f"members_not_worse_off_vs_{kind}"] for r in records],
                     label=f"Compared with {kind}", color=colors[kind], linewidth=1,
                     marker="o", markersize=3, linestyle=":")
    axes[1].set(xlabel=label, ylabel="Members not worse off", ylim=(-.5, member_count + .5))
    axes[1].set_yticks(sorted(set([0, member_count // 4, member_count // 2,
                                 3 * member_count // 4, member_count])))
    axes[1].legend()
    for ax in axes:
        ax.axvline(base_value, color="#777777", linestyle=":")
        ax.grid(alpha=.25)
    _label_panels(axes)
    fig.tight_layout()
    _save_report_figure(fig,output_dir,'settlement_sensitivity')

    plot_report_contract_sensitivity(rows, output_dir, dimension, base_value, thresholds)


@_report_style
def plot_report_contract_sensitivity(rows, output_dir, dimension, base_value, thresholds=None):
    """Save concise Q1 figures: costs (DKK/day), and cap-study peaks (kW).

    The discount figure uses every point. The cap figure focuses on sampled
    factors 0.8--2.5, covering the base case and both default break-even brackets.
    If a custom sweep has no points in that window, its full range is shown.
    Full-range figures and all numerical results are retained by the caller.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {"R": "#1f77b4", "I": "#ff7f0e", "C": "#2ca02c"}
    selected = rows
    if dimension == "cap":
        focused = [r for r in rows if 0.8 <= r["parameter_value"] <= 2.5]
        if focused:
            selected = focused
    by_model = {
        kind: sorted([r for r in selected if r["model"] == kind],
                     key=lambda r: r["parameter_value"])
        for kind in colors
    }
    x = [r["parameter_value"] for r in by_model["C"]]
    nrows = 1 if dimension == "discount" else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(6.5, 2.5 if nrows == 1 else 3.9),
                             sharex=True, squeeze=False)
    cost_ax = axes[0, 0]
    line_styles = {"R": "--", "I": ":", "C": "-"}
    for kind, records in by_model.items():
        values = [r["parameter_value"] for r in records]
        style = line_styles[kind]
        cost_ax.plot(values, [r["total_objective_DKK"] for r in records],
                     color=colors[kind], linestyle=style, linewidth=2, label=f"Model {kind}")
        if nrows == 2:
            axes[1, 0].plot(values, [r["metered_peak_import_kW"] for r in records],
                            color=colors[kind], linestyle=style, linewidth=2)
    cost_ax.set_ylabel("Community cost [DKK/day]")
    if nrows == 2:
        _label_panels(axes)
    if thresholds:
        reference_cost = by_model["R"][0]["total_objective_DKK"]
        for kind in ("I", "C"):
            for bracket in thresholds[kind]["break_even_brackets"]:
                low, high = bracket["lower"], bracket["upper"]
                middle = (low + high) / 2
                if min(x) <= middle <= max(x):
                    cost_ax.scatter([middle], [reference_cost], color=colors[kind], s=25, zorder=5)
                    cost_ax.annotate(f"{kind} break-even: {middle:.3f}",
                                     xy=(middle, reference_cost), xytext=(12, 16),
                                     textcoords="offset points", color=colors[kind], fontsize=8,
                                     bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    for ax in axes.flat:
        if min(x) <= base_value <= max(x):
            ax.axvline(base_value, color="#777777", linestyle=":", label="Base contract")
        ax.grid(alpha=.3)
    cost_ax.legend(ncol=4, fontsize=8)
    axes[-1, 0].set_xlabel("Tariff discount beta" if dimension == "discount" else "Cap-energy factor f")
    bottom_margin = .02
    if nrows == 2:
        peak_ax = axes[1, 0]
        peak_ax.plot(x, [r["cap_max_kW"] for r in by_model["C"]],
                     color="black", linestyle="-.", linewidth=1.3, label="Hourly cap")
        peak_ax.set_ylabel("Peak metered import [kW]")
        peak_ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(rect=(0, bottom_margin, 1, 1), h_pad=1.5)
    _save_report_figure(fig,output_dir,'report_contract_sensitivity')


# ==========================================================
# QUESTION 3: STOCHASTIC PRICING AND OOS ANALYSIS
# ==========================================================

def _q3_equal_probabilities(rows):
    """Validate equal scenario weights for unweighted distribution plots."""
    weights = np.array([float(r['probability']) for r in rows])
    if not len(weights) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Scenario probabilities must be finite and nonnegative')
    if not np.isclose(weights.sum(), 1, atol=1e-9, rtol=0):
        raise ValueError('Scenario probabilities must sum to one')
    if not np.allclose(weights, weights[0], atol=1e-9, rtol=0):
        raise ValueError('This distribution plot requires equally weighted scenarios')


def _q3_read_csv(path, method, name, *, optional=False):
    if not path.is_file():
        if optional:
            return []
        raise FileNotFoundError(f'{method}: required {name} not found at {path}')
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows and not optional:
        raise ValueError(f'{method}: {name} is empty')
    return rows


def _q3_plot_number(row, field, context):
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{context}: missing or invalid {field}') from error
    if not np.isfinite(value):
        raise ValueError(f'{context}: nonfinite {field}')
    return value


def _q3_validate_fixed_price_method(method, folder):
    metadata_path = folder / 'evaluation_metadata.json'
    if not metadata_path.is_file():
        raise FileNotFoundError(f'{method}: required metadata not found at {metadata_path}')
    with metadata_path.open(encoding='utf-8') as stream:
        metadata = json.load(stream)
    if metadata.get('response_method') != method:
        raise ValueError(f'{method}: response method does not match evaluation metadata')

    scenario_rows = _q3_read_csv(folder / 'scenario_metrics.csv', method, 'scenario_metrics.csv')
    hourly_rows = _q3_read_csv(folder / 'hourly_metrics.csv', method, 'hourly_metrics.csv')
    summary_rows = _q3_read_csv(
        folder / 'summary_metrics.csv', method, 'summary_metrics.csv', optional=True
    )
    raw_ids = metadata.get('scenario_ids')
    if not isinstance(raw_ids, list):
        raise ValueError(f'{method}: metadata has no scenario ID list')
    expected_ids = [str(value) for value in raw_ids]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError(f'{method}: metadata has missing or duplicate scenario IDs')
    try:
        scenario_count = int(metadata['scenario_count'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{method}: metadata has an invalid scenario count') from error
    if scenario_count != len(expected_ids):
        raise ValueError(f'{method}: metadata scenario count does not match its IDs')

    metadata_probabilities = metadata.get('scenario_probabilities')
    if not isinstance(metadata_probabilities, dict):
        raise ValueError(f'{method}: metadata has no scenario probability mapping')
    try:
        probabilities = {
            sid: float(metadata_probabilities[sid]) for sid in expected_ids
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{method}: metadata scenario probabilities are incomplete') from error
    weights = np.array([probabilities[sid] for sid in expected_ids], dtype=float)
    if (not np.all(np.isfinite(weights)) or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1, atol=1e-9, rtol=0)):
        raise ValueError(f'{method}: invalid scenario probabilities in metadata')

    scenarios_by_id = {}
    for row in scenario_rows:
        sid = str(row.get('scenario_id', ''))
        if not sid or sid in scenarios_by_id:
            raise ValueError(f'{method}: missing or duplicate scenario row for ID {sid!r}')
        scenarios_by_id[sid] = row
    if set(scenarios_by_id) != set(expected_ids):
        raise ValueError(f'{method}: scenario_metrics.csv IDs differ from metadata')
    scenario_rows = [scenarios_by_id[sid] for sid in expected_ids]

    try:
        objective_tolerance = float(metadata['objective_reconstruction_tolerance_DKK'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{method}: metadata has no valid objective tolerance') from error
    if not np.isfinite(objective_tolerance) or objective_tolerance < 0:
        raise ValueError(f'{method}: invalid objective reconstruction tolerance')
    for sid, row in zip(expected_ids, scenario_rows):
        context = f'{method}, scenario {sid}'
        row_probability = _q3_plot_number(row, 'probability', context)
        if not np.isclose(row_probability, probabilities[sid], atol=1e-12, rtol=0):
            raise ValueError(f'{context}: scenario probability differs from metadata')
        component_sum = sum(
            _q3_plot_number(row, field, context) for field, _ in Q3_COST_COMPONENTS
        )
        total = _q3_plot_number(row, 'total_community_objective_DKK', context)
        if abs(component_sum - total) > objective_tolerance:
            raise ValueError(
                f'{context}: cost components sum to {component_sum:.12g} DKK, '
                f'but exported objective is {total:.12g} DKK'
            )
        _q3_plot_number(row, 'manager_surplus_DKK', context)

    hourly_by_id = {sid: [] for sid in expected_ids}
    for row in hourly_rows:
        sid = str(row.get('scenario_id', ''))
        if sid not in hourly_by_id:
            raise ValueError(f'{method}: hourly metrics contain unexpected scenario ID {sid!r}')
        hourly_by_id[sid].append(row)
    prices_by_hour = {}
    for sid in expected_ids:
        context = f'{method}, scenario {sid}'
        rows = hourly_by_id[sid]
        try:
            hours = [int(row['hour']) for row in rows]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'{context}: hourly metrics contain an invalid hour') from error
        if sorted(hours) != list(range(1, 25)):
            raise ValueError(f'{context}: hourly metrics must contain each hour 1–24 exactly once')
        for row in rows:
            hour_context = f'{context}, hour {row["hour"]}'
            if not np.isclose(
                _q3_plot_number(row, 'probability', hour_context),
                probabilities[sid], atol=1e-12, rtol=0,
            ):
                raise ValueError(f'{hour_context}: hourly probability differs from metadata')
            _q3_plot_number(row, 'community_import_kW', hour_context)
            _q3_plot_number(row, 'capacity_limit_kW', hour_context)
            price = _q3_plot_number(row, 'internal_price_DKK_per_kWh', hour_context)
            hour = int(row['hour'])
            if hour in prices_by_hour and not np.isclose(
                price, prices_by_hour[hour], atol=1e-12, rtol=0,
            ):
                raise ValueError(f'{hour_context}: fixed price varies across scenarios')
            prices_by_hour[hour] = price

    if summary_rows:
        if len(summary_rows) != 1:
            raise ValueError(f'{method}: summary_metrics.csv must contain one evaluation row')
        summary = summary_rows[0]
        if 'expected_community_objective_DKK' in summary:
            reconstructed_expected = sum(
                probabilities[sid] * _q3_plot_number(
                    row, 'total_community_objective_DKK', f'{method}, scenario {sid}'
                )
                for sid, row in zip(expected_ids, scenario_rows)
            )
            exported_expected = _q3_plot_number(
                summary, 'expected_community_objective_DKK', f'{method} summary'
            )
            if abs(reconstructed_expected - exported_expected) > objective_tolerance:
                raise ValueError(
                    f'{method}: probability-weighted scenario objective '
                    f'{reconstructed_expected:.12g} DKK differs from summary '
                    f'{exported_expected:.12g} DKK'
                )

    return {
        'metadata': metadata,
        'scenario_rows': scenario_rows,
        'hourly_rows': hourly_rows,
        'summary_rows': summary_rows,
        'scenario_ids': expected_ids,
        'probabilities': probabilities,
        'prices_by_hour': prices_by_hour,
    }


def load_q3_response_plot_data(evaluation_dir):
    """Load and validate the methods requested in a matched fixed-price run."""
    root = Path(evaluation_dir)
    first = Q3_RESPONSE_ORDER[0]
    optimistic = _q3_validate_fixed_price_method(first, root / first)
    reference_metadata = optimistic['metadata']
    mode = reference_metadata.get('response_mode')
    if mode not in {'both', 'all'}:
        raise ValueError(f'{root}: response figures require --q3-response-mode both or all')
    additional_methods = Q3_RESPONSE_ORDER[1:2] if mode == 'both' else Q3_RESPONSE_ORDER[1:]
    methods = {first: optimistic}
    for method in additional_methods:
        methods[method] = _q3_validate_fixed_price_method(method, root / method)
    shared_settings = (
        'community', 'day', 'price_source', 'response_mode', 'scenario_count', 'seed',
        'scenario_ids', 'optimal_face_tolerance_DKK', 'constraint_tolerance',
        'objective_reconstruction_tolerance_DKK',
    )
    for field in shared_settings:
        if field not in reference_metadata:
            raise ValueError(f'{Q3_RESPONSE_ORDER[0]}: metadata is missing evaluation setting {field}')
    for method in additional_methods:
        metadata = methods[method]['metadata']
        if metadata.get('price_export') != reference_metadata.get('price_export'):
            raise ValueError(f'{method}: price export differs from the optimistic run')
        for field in shared_settings:
            if field not in metadata:
                raise ValueError(f'{method}: metadata is missing evaluation setting {field}')
            reference = reference_metadata.get(field)
            candidate = metadata.get(field)
            if isinstance(reference, (int, float)) and isinstance(candidate, (int, float)):
                matches = np.isclose(reference, candidate, atol=1e-12, rtol=0)
            else:
                matches = reference == candidate
            if not matches:
                raise ValueError(
                    f'{method}: evaluation setting {field} differs from '
                    f'{Q3_RESPONSE_ORDER[0]}'
                )
        if methods[method]['scenario_ids'] != methods[Q3_RESPONSE_ORDER[0]]['scenario_ids']:
            raise ValueError(f'{method}: scenario IDs differ from other response methods')
        for sid in methods[Q3_RESPONSE_ORDER[0]]['scenario_ids']:
            if not np.isclose(
                methods[method]['probabilities'][sid],
                methods[Q3_RESPONSE_ORDER[0]]['probabilities'][sid],
                atol=1e-12, rtol=0,
            ):
                raise ValueError(f'{method}: scenario probabilities differ for ID {sid}')
        reference_prices = methods[Q3_RESPONSE_ORDER[0]]['prices_by_hour']
        candidate_prices = methods[method]['prices_by_hour']
        if set(reference_prices) != set(candidate_prices) or any(
            not np.isclose(
                candidate_prices[hour], reference_prices[hour], atol=1e-12, rtol=0,
            )
            for hour in reference_prices
        ):
            raise ValueError(f'{method}: fixed-price vector differs from other response methods')
    return {'evaluation_dir': root, 'settings': reference_metadata, 'methods': methods}


def _q3_response_plot_data(evaluation_data):
    if isinstance(evaluation_data, (str, Path)):
        return load_q3_response_plot_data(evaluation_data)
    if isinstance(evaluation_data, Mapping):
        methods = evaluation_data.get('methods')
        if isinstance(methods, Mapping) and {'optimistic', 'independent'} <= methods.keys():
            return evaluation_data
    raise TypeError('Expected an evaluation directory or loaded Q3 response plot data')


def _q3_response_weights(method_data):
    return np.array(
        [method_data['probabilities'][sid] for sid in method_data['scenario_ids']],
        dtype=float,
    )


@_report_style
def plot_q3_response_cost_decomposition(evaluation_data, output_dir):
    """Plot expected community cost components for all fixed-price responses."""
    data = _q3_response_plot_data(evaluation_data)
    methods = data['methods']
    expected_components = np.zeros((len(methods), len(Q3_COST_COMPONENTS)))
    expected_totals = np.zeros(len(methods))
    tolerance = float(data['settings'].get('objective_reconstruction_tolerance_DKK', 1e-5))
    for index, (method, method_data) in enumerate(methods.items()):
        rows = method_data['scenario_rows']
        weights = _q3_response_weights(method_data)
        for component_index, (field, _) in enumerate(Q3_COST_COMPONENTS):
            values = np.array([
                _q3_plot_number(row, field, f'{method} expected cost')
                for row in rows
            ])
            expected_components[index, component_index] = weights @ values
        totals = np.array([
            _q3_plot_number(row, 'total_community_objective_DKK', f'{method} expected cost')
            for row in rows
        ])
        expected_totals[index] = weights @ totals
        if abs(expected_components[index].sum() - expected_totals[index]) > tolerance:
            raise ValueError(f'{method}: expected cost components do not sum to the expected objective')

    fig, ax = plt.subplots(figsize=(6.3, 3.4), layout='constrained')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    x = np.arange(len(methods))
    positive = np.zeros(len(methods))
    negative = positive.copy()
    component_colors = ('#4477AA', '#EE6677', '#228833', '#CCBB44', '#AA3377')
    for index, (_, label) in enumerate(Q3_COST_COMPONENTS):
        values = expected_components[:, index]
        bottoms = np.where(values >= 0, positive, negative)
        ax.bar(x, values, bottom=bottoms, color=component_colors[index], label=label)
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    for index, total in enumerate(expected_totals):
        stack_top = positive[index] if positive[index] else negative[index]
        ax.annotate(
            f'{total:.1f}', (x[index], stack_top), xytext=(0, 4),
            textcoords='offset points', ha='center', va='bottom', fontsize=8,
        )
    ax.axhline(0, color='#444444', lw=.8)
    ax.set_xticks(x, [Q3_RESPONSE_LABELS[name] for name in methods])
    ax.set_ylabel('Expected community cost [DKK/day]')
    ax.grid(axis='y', alpha=.17)
    ax.set_axisbelow(True)
    ax.margins(y=.16)
    ax.legend(ncol=2, loc='upper left', frameon=False)
    _save_report_figure(fig, output_dir, 'q3_response_cost_decomposition', dpi=300)


def _q3_weighted_empirical_quantile(values, weights, quantile):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = min(int(np.searchsorted(cumulative, quantile, side='left')), len(order) - 1)
    return values[order[index]]


@_report_style
def plot_q3_response_import_profiles(evaluation_data, output_dir):
    """Plot weighted mean imports and 5th–95th percentile scenario bands."""
    data = _q3_response_plot_data(evaluation_data)
    fig, ax = plt.subplots(figsize=(6.3, 3.5), layout='constrained')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    reference_hours = reference_capacity = None
    for method, method_data in data['methods'].items():
        rows = method_data['hourly_rows']
        hours, imports, weights = _q3_hourly_matrix(rows, 'community_import_kW')
        _, capacities, _ = _q3_hourly_matrix(rows, 'capacity_limit_kW')
        if not np.array_equal(hours, np.arange(1, 25)):
            raise ValueError(f'{method}: hourly import profile must cover hours 1–24')
        if not np.allclose(capacities, capacities[0], atol=1e-9, rtol=0):
            raise ValueError(f'{method}: capacity limit varies across scenarios')
        capacity = capacities[0]
        if reference_hours is not None and (
            not np.array_equal(hours, reference_hours)
            or not np.allclose(capacity, reference_capacity, atol=1e-9, rtol=0)
        ):
            raise ValueError('Response methods have different hours or capacity limits')
        reference_hours, reference_capacity = hours, capacity
        color = Q3_RESPONSE_COLORS[method]
        mean_import = weights @ imports
        if np.allclose(weights, weights[0], atol=1e-12, rtol=0):
            lower, upper = np.percentile(imports, [5, 95], axis=0)
        else:
            lower = np.array([
                _q3_weighted_empirical_quantile(imports[:, hour], weights, .05)
                for hour in range(imports.shape[1])
            ])
            upper = np.array([
                _q3_weighted_empirical_quantile(imports[:, hour], weights, .95)
                for hour in range(imports.shape[1])
            ])
        ax.fill_between(hours, lower, upper, color=color, alpha=.14, linewidth=0)
        ax.plot(hours, mean_import, color=color, lw=1.7, label=Q3_RESPONSE_LABELS[method])
    if reference_hours is None:
        raise ValueError('No hourly response metrics are available')
    ax.plot(reference_hours, reference_capacity, '--', color='#444444', lw=1,
            label='DSO capacity limit')
    ax.set(xlabel='Hour of day', ylabel='Community import [kW]', xlim=(1, 24))
    ax.set_xticks([1, 4, 7, 10, 13, 16, 19, 22, 24])
    ax.grid(axis='y', alpha=.17)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    band_position = len(data['methods'])
    handles.insert(band_position, Patch(facecolor='#777777', alpha=.18, label='5th–95th percentile band'))
    labels.insert(band_position, '5th–95th percentile band')
    ax.legend(handles, labels, ncol=2, frameon=False)
    _save_report_figure(fig, output_dir, 'q3_response_import_profiles', dpi=300)


def _plot_q3_response_distribution(evaluation_data, output_dir, *, field, ylabel, stem,
                                   zero_reference=False):
    """Use empirical boxplot statistics and probability-weighted expected markers."""
    data = _q3_response_plot_data(evaluation_data)
    methods = data['methods']
    values = []
    expected = []
    for method, method_data in methods.items():
        rows = method_data['scenario_rows']
        weights = _q3_response_weights(method_data)
        samples = np.array([
            _q3_plot_number(row, field, f'{method} distribution')
            for row in rows
        ])
        values.append(samples)
        expected.append(float(weights @ samples))

    fig, ax = plt.subplots(figsize=(6.3, 3.4), layout='constrained')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    boxplot = ax.boxplot(
        values, whis=1.5, showfliers=True, patch_artist=True,
        medianprops={'color': '#222222', 'linewidth': 1.2},
        flierprops={'marker': 'o', 'markersize': 2.8, 'markerfacecolor': '#666666',
                    'markeredgecolor': '#666666', 'alpha': .55},
    )
    for patch, method in zip(boxplot['boxes'], methods):
        patch.set_facecolor(Q3_RESPONSE_COLORS[method])
        patch.set_alpha(.55)
        patch.set_edgecolor(Q3_RESPONSE_COLORS[method])
    ax.scatter(
        np.arange(1, len(methods) + 1), expected,
        marker='D', s=26, facecolor='white', edgecolor='#222222', linewidth=.9,
        zorder=4, label='Probability-weighted expected value',
    )
    if zero_reference:
        ax.axhline(0, color='#444444', linestyle='--', lw=1, label='Budget balance')
    ax.set_xticks(
        np.arange(1, len(methods) + 1),
        [Q3_RESPONSE_LABELS[name] for name in methods],
    )
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.17)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='best')
    _save_report_figure(fig, output_dir, stem, dpi=300)


def plot_q3_response_cost_distribution(evaluation_data, output_dir):
    """Plot community-cost distributions and probability-weighted expectations."""
    _plot_q3_response_distribution(
        evaluation_data, output_dir, field='total_community_objective_DKK',
        ylabel='Community cost [DKK/day]', stem='q3_response_cost_distribution',
    )


def plot_q3_response_manager_surplus(evaluation_data, output_dir):
    """Plot manager-surplus distributions and the budget-balance reference."""
    _plot_q3_response_distribution(
        evaluation_data, output_dir, field='manager_surplus_DKK',
        ylabel='Manager surplus [DKK/day]', stem='q3_response_manager_surplus',
        zero_reference=True,
    )


def plot_q3_report_overview(series, output_dir):
    """Plot paired test-day costs, congestion charges and manager balances."""
    from matplotlib.lines import Line2D

    modes = ("optimistic", "independent")
    labels = list(dict.fromkeys(label for label, _ in series))
    ticks = np.arange(len(labels))
    markers = dict(zip(modes, ("o", "s")))
    offsets = dict(zip(modes, (-.16, .16)))
    keys = [Line2D([], [], color=Q3_RESPONSE_COLORS[mode], marker=markers[mode],
                   label=mode.capitalize()) for mode in modes]
    with plt.rc_context(REPORT_STYLE):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.55, 2.45), layout="constrained")
        for ax, field, xlabel in zip(
            axes,
            ("total_community_objective_DKK", "congestion_penalty_DKK"),
            ("Community cost [DKK/day]", "Congestion charge [DKK/day]"),
        ):
            for mode in modes:
                color = Q3_RESPONSE_COLORS[mode]
                for position, label in enumerate(labels):
                    values = [float(row[field]) for row in series[label, mode]]
                    low, high = np.percentile(values, [5, 95])
                    ax.hlines(position + offsets[mode], low, high, color=color, lw=1.5)
                    ax.scatter(np.mean(values), position + offsets[mode], marker=markers[mode],
                               color=color, s=22, zorder=3)
            ax.set_xlabel(xlabel)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
        axes[0].set_yticks(ticks, labels)
        axes[0].invert_yaxis()
        axes[1].set_xlim(left=0)
        axes[0].legend(handles=keys, loc="upper left", bbox_to_anchor=(0, 1.22),
                       ncol=2, frameon=False, borderaxespad=0)
        _label_panels(axes)
        _save_report_figure(fig, output_dir, "q3_main_cost_distribution")

        fig, ax = plt.subplots(figsize=(6.55, 2.38), layout="constrained")
        for mode in modes:
            color = Q3_RESPONSE_COLORS[mode]
            for position, label in enumerate(labels):
                values = [float(row["manager_surplus_DKK"]) for row in series[label, mode]]
                low, high = np.percentile(values, [5, 95])
                ax.hlines(position + offsets[mode], low, high, color=color, lw=1.5)
                ax.scatter(np.mean(values), position + offsets[mode], marker=markers[mode],
                           color=color, s=24, zorder=3)
        balance = ax.axvline(0, color="#555555", linestyle="--", lw=.9, label="Budget balance")
        ax.set_yticks(ticks, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Manager surplus [DKK/day]")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(handles=[*keys, balance], loc="upper left", bbox_to_anchor=(0, 1.20),
                  ncol=3, frameon=False, borderaxespad=0)
        _save_report_figure(fig, output_dir, "q3_manager_surplus")


@_report_style
def plot_q3_member_losses(expected_ir, scenario_ir, output_dir, *, tolerance=1e-5):
    """Compare mean daily losses for members exposed under either price vector."""
    if expected_ir.keys() != scenario_ir.keys():
        raise ValueError("The two strategies must have the same members")
    exposed = [member for member in expected_ir if max(expected_ir[member], scenario_ir[member]) > tolerance]
    members = sorted(exposed, key=lambda member: (-max(expected_ir[member], scenario_ir[member]), member))

    fig, ax = plt.subplots(figsize=(6.55, max(2.2, 1.0 + .26 * len(members))), layout="constrained")
    positions = np.arange(len(members))
    expected = [expected_ir[member] for member in members]
    scenario = [scenario_ir[member] for member in members]
    ax.hlines(positions, expected, scenario, color="#BBBBBB", linewidth=1.1)
    ax.scatter(expected, positions, color="#666666", marker="o", s=25, zorder=3,
               label="Expected IR")
    ax.scatter(scenario, positions, color=DP_COLORS["soft_IR"], marker="D", s=27, zorder=3,
               label="Scenario-wise IR")
    ax.set_yticks(positions, members)
    ax.invert_yaxis()
    ax.set_xlim(left=-.12, right=max([1., *expected, *scenario]) * 1.09)
    ax.set_xlabel("Mean positive loss against Model I [DKK/day]")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    if members:
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.20), ncol=2, frameon=False, borderaxespad=0)
    else:
        ax.text(.5, .5, "All members have zero loss within tolerance", transform=ax.transAxes,
                ha="center", va="center")
    _save_report_figure(fig, output_dir, "q3_member_losses")


@_report_style
def plot_q3_implementation_gap(rows, output_dir):
    """Compare optimistic and independently evaluated expected costs [DKK/day]."""
    fields = [('in_sample_expected_cost_DKK', 'Optimistic IS'),
              ('independent_in_sample_cost_DKK', 'Independent IS'),
              ('out_of_sample_expected_cost_DKK', 'Independent OOS')]
    rows = [r for r in rows if any(r.get(k) not in (None, '') for k, _ in fields)]
    if not rows:
        raise ValueError('No expected community costs available for implementation-gap plot')
    fig, ax = plt.subplots(figsize=(6.3, 3.2), layout='constrained')
    x = np.arange(len(rows)); width = .8 / len(fields)
    for j, (field, label) in enumerate(fields):
        values = [float(r[field]) if r.get(field) not in (None, '') else np.nan for r in rows]
        ax.bar(x - .4 + (j + .5) * width, values, width, label=label)
    ax.set_xticks(x, [r['strategy'] for r in rows], rotation=25, ha='right')
    ax.set_ylabel('Expected community cost [DKK/day]')
    ax.legend(ncol=3); ax.grid(axis='y', alpha=.17); ax.set_axisbelow(True)
    _save_report_figure(fig, output_dir, 'q3_implementation_gap')


@_report_style
def plot_q3_cost_distribution(scenarios, output_dir):
    """Plot equally weighted OOS costs and the empirical upper-tail CVaR 95%."""
    labels = list(scenarios); values = []
    for label in labels:
        rows = scenarios[label]; _q3_equal_probabilities(rows)
        costs = np.array([float(r['total_community_objective_DKK']) for r in rows])
        if not np.all(np.isfinite(costs)):
            raise ValueError(f'{label}: nonfinite community costs')
        values.append(costs)
    if not values:
        raise ValueError('No OOS scenario costs available')
    fig, ax = plt.subplots(figsize=(6.3, 3.2), layout='constrained')
    ax.boxplot(values, whis=(5, 95), showmeans=True, showfliers=True)
    for i, costs in enumerate(values, 1):
        # Fractional tail weighting also handles counts not divisible by 20.
        ordered = np.sort(costs)[::-1]; tail = .05 * len(ordered)
        whole = int(np.floor(tail)); fraction = tail - whole
        cvar = (ordered[:whole].sum() + (fraction * ordered[whole] if fraction else 0)) / tail
        ax.scatter(i, cvar, marker='D', s=25, color='#CC79A7', zorder=4,
                   label='CVaR 95%' if i == 1 else None)
    ax.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=25, ha='right')
    ax.set_ylabel('Community cost [DKK/day]'); ax.legend(); ax.grid(axis='y', alpha=.17)
    _save_report_figure(fig, output_dir, 'q3_cost_distribution')


@_report_style
def plot_q3_manager_surplus(scenarios, output_dir):
    """Plot realized manager surplus [DKK/day] from equally weighted scenarios."""
    labels = list(scenarios); values = []
    for label in labels:
        rows = scenarios[label]; _q3_equal_probabilities(rows)
        values.append([float(r['manager_surplus_DKK']) for r in rows])
    if not values:
        raise ValueError('No manager-surplus scenarios available')
    fig, ax = plt.subplots(figsize=(6.3, 3.2), layout='constrained')
    ax.boxplot(values, whis=(5, 95), showmeans=True, showfliers=True)
    ax.axhline(0, color='#444444', lw=.9)
    ax.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=25, ha='right')
    ax.set_ylabel('Manager surplus [DKK/day]'); ax.grid(axis='y', alpha=.17)
    _save_report_figure(fig, output_dir, 'q3_manager_surplus')


def _q3_hourly_matrix(rows, field):
    """Return hours, scenario matrix, and weights for a complete hourly table."""
    grouped = {}
    for row in rows:
        grouped.setdefault(str(row['scenario_id']), []).append(row)
    if not grouped:
        raise ValueError('Hourly table is empty')
    matrix, probabilities, hours = [], [], None
    for sid, records in grouped.items():
        records = sorted(records, key=lambda r: int(r['hour']))
        current = [int(r['hour']) for r in records]
        if len(current) != len(set(current)) or (hours is not None and current != hours):
            raise ValueError(f'Scenario {sid}: inconsistent hourly rows')
        hours = current
        p = np.array([float(r['probability']) for r in records])
        if not np.allclose(p, p[0], atol=1e-12, rtol=0):
            raise ValueError(f'Scenario {sid}: inconsistent probabilities')
        probabilities.append(p[0]); matrix.append([float(r[field]) for r in records])
    matrix = np.asarray(matrix); probabilities = np.asarray(probabilities)
    if (not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-9, rtol=0)):
        raise ValueError('Invalid hourly values or scenario probabilities')
    return np.asarray(hours), matrix, probabilities


@_report_style
def plot_q3_import_profiles(hourly, output_dir):
    """Expected import and scenario 10th–90th percentile band [kW]."""
    fig, ax = plt.subplots(figsize=(6.3, 4.2), layout='constrained')
    reference_hours = reference_cap = None
    for label, rows in hourly.items():
        hours, imports, weights = _q3_hourly_matrix(rows, 'community_import_kW')
        if not np.allclose(weights, weights[0], atol=1e-9, rtol=0):
            raise ValueError('Import percentiles require equally weighted scenarios')
        cap_hours, caps, _ = _q3_hourly_matrix(rows, 'capacity_limit_kW')
        if not np.array_equal(hours, cap_hours) or not np.allclose(caps, caps[0], atol=1e-9):
            raise ValueError(f'{label}: inconsistent capacity limits')
        if reference_hours is not None and (not np.array_equal(hours, reference_hours)
                                           or not np.allclose(caps[0], reference_cap)):
            raise ValueError('Strategies must have matching hours and capacity limits')
        reference_hours, reference_cap = hours, caps[0]
        line, = ax.plot(hours, weights @ imports, label=label)
        lo, hi = np.percentile(imports, [10, 90], axis=0)
        ax.fill_between(hours, lo, hi, color=line.get_color(), alpha=.13)
    if reference_hours is None:
        raise ValueError('No hourly metrics available')
    ax.plot(reference_hours, reference_cap, '--', color='#555555', label='DSO cap')
    ax.set(xlabel='Hour', ylabel='Community import [kW]')
    ax.grid(axis='y', alpha=.17)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=2)
    _save_report_figure(fig, output_dir, 'q3_import_profiles')


@_report_style
def plot_q3_congestion_heatmap(hourly, output_dir, *, tolerance=1e-6):
    """Heatmaps of expected exceedance [kW] and hourly violation probability [%]."""
    labels, magnitude, frequency, common_hours = [], [], [], None
    for label, rows in hourly.items():
        hours, excess, weights = _q3_hourly_matrix(rows, 'capacity_exceedance_kW')
        if common_hours is not None and not np.array_equal(hours, common_hours):
            raise ValueError('Strategy hours differ')
        common_hours = hours; labels.append(label)
        magnitude.append(weights @ excess); frequency.append(100 * (weights @ (excess > tolerance)))
    if not labels:
        raise ValueError('No hourly congestion data available')
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.7), layout='constrained')
    for ax, data, label in zip(axes, (magnitude, frequency), ('Exceedance [kW]', 'Probability [%]')):
        im = ax.imshow(data, aspect='auto', interpolation='nearest', origin='upper')
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xticks(range(len(common_hours)), common_hours)
        fig.colorbar(im, ax=ax, label=label)
    axes[-1].set_xlabel('Hour'); _label_panels(axes)
    _save_report_figure(fig, output_dir, 'q3_congestion_heatmap')


@_report_style
def plot_q3_cost_breakdown(scenarios, output_dir):
    """Probability-weighted community cost components [DKK/day]."""
    fields = [('energy_market_DKK', 'Energy market'), ('grid_tariffs_DKK', 'Grid tariffs'),
              ('pv_production_DKK', 'PV production'), ('disutility_DKK', 'Disutility'),
              ('congestion_penalty_DKK', 'Congestion penalty')]
    labels = list(scenarios)
    if not labels:
        raise ValueError('No scenario metrics available')
    totals = []
    for label in labels:
        rows = scenarios[label]
        probabilities = np.array([float(r['probability']) for r in rows])
        if (not len(probabilities) or np.any(probabilities < 0)
                or not np.all(np.isfinite(probabilities))
                or not np.isclose(probabilities.sum(), 1, atol=1e-9, rtol=0)):
            raise ValueError(f'{label}: invalid scenario probabilities')
        totals.append([sum(p * float(row[field]) for p, row in zip(probabilities, rows))
                       for field, _ in fields])
    totals = np.asarray(totals)
    if not np.all(np.isfinite(totals)):
        raise ValueError('Nonfinite cost components')
    fig, ax = plt.subplots(figsize=(6.3, 3.2), layout='constrained')
    x = np.arange(len(labels)); positive = np.zeros(len(labels)); negative = positive.copy()
    for j, (_, name) in enumerate(fields):
        values = totals[:, j]; bottom = np.where(values >= 0, positive, negative)
        ax.bar(x, values, bottom=bottom, label=name)
        positive += np.maximum(values, 0); negative += np.minimum(values, 0)
    ax.axhline(0, color='#444444', lw=.8)
    ax.set_xticks(x, labels, rotation=25, ha='right')
    ax.set_ylabel('Expected cost [DKK/day]'); ax.legend(ncol=2)
    _save_report_figure(fig, output_dir, 'q3_cost_breakdown')


@_report_style
def plot_q3_price_dispatch(diagnostics, output_dir, *, scenario_id):
    """Compare saved optimistic and independent dispatch for one shared scenario.

    ``diagnostics`` maps strategy names to hourly diagnostic CSV records. The
    caller supplies a common scenario ID and chooses the training configurations.
    """
    if not diagnostics:
        raise ValueError('No training diagnostics supplied')
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 5), sharex=True, layout='constrained')
    reference_hours = reference_cap = None
    for name, rows in diagnostics.items():
        selected = sorted((r for r in rows if str(r['scenario']) == str(scenario_id)),
                          key=lambda r: int(r['hour']))
        if not selected:
            raise ValueError(f'{name}: scenario {scenario_id} is missing')
        hours = np.array([int(r['hour']) for r in selected])
        cap = np.array([float(r['cap_kW']) for r in selected])
        if len(set(hours)) != len(hours):
            raise ValueError(f'{name}: duplicate diagnostic hours')
        if reference_hours is not None and (not np.array_equal(hours, reference_hours)
                                           or not np.allclose(cap, reference_cap)):
            raise ValueError('Diagnostic scenarios have different hours or capacity limits')
        reference_hours, reference_cap = hours, cap
        for ax, field in zip(axes, ('price_DKK_per_kWh', 'optimistic_import_kW',
                                    'independent_import_kW')):
            values = np.array([float(r[field]) for r in selected])
            if not np.all(np.isfinite(values)):
                raise ValueError(f'{name}: invalid {field}')
            ax.step(hours, values, where='mid', label=name)
    for ax in axes[1:]:
        ax.step(reference_hours, reference_cap, where='mid', color='#555555', ls='--', label='DSO cap')
    axes[0].set_ylabel('Internal price [DKK/kWh]')
    axes[1].set_ylabel('Optimistic import [kW]')
    axes[2].set(ylabel='Independent import [kW]', xlabel='Hour')
    for ax in axes:
        ax.grid(axis='y', alpha=.17); ax.legend(ncol=2)
    _label_panels(axes)
    _save_report_figure(fig, output_dir, 'q3_price_dispatch')
