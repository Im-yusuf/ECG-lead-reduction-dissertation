"""Build the README figures from the saved experiment results.

Reads the per-run metrics in `artifacts/results/` and the Integrated Gradients
exports in `artifacts/figures/xai/`, then writes a light and a dark PNG of each
figure to `docs/assets/` so the README can switch with GitHub's theme. No
dataset, checkpoints or GPU are needed, only NumPy and matplotlib:

    python scripts/make_readme_figures.py

The original dissertation figures in `artifacts/figures/` are left untouched.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR  = PROJECT_ROOT / "artifacts" / "results"
XAI_DIR      = PROJECT_ROOT / "artifacts" / "figures" / "xai"
OUTPUT_DIR   = PROJECT_ROOT / "docs" / "assets"


# Mirrors LEAD_CONFIGS in ecg_lead_reduction/core/config.py. It is repeated here
# because importing the package config pulls in torch, which this script avoids.
LEAD_NAMES_12 = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
LEAD_CONFIGS = {
    '12-lead': LEAD_NAMES_12,
    '6-lead':  ['I', 'II', 'III', 'aVR', 'aVL', 'aVF'],
    '4-lead':  ['I', 'II', 'V1', 'V5'],
    '3-lead':  ['I', 'II', 'III'],
    '2-lead':  ['I', 'II'],
    '1-lead':  ['II'],
}
CONFIG_ORDER = list(LEAD_CONFIGS)
CHEST_LEADS  = {'V1', 'V2', 'V3', 'V4', 'V5', 'V6'}

# III, aVR, aVL and aVF are fixed linear combinations of I and II (Einthoven's
# and Goldberger's relations), so a recorder only needs I and II to produce all six.
DERIVED_LEADS = {'III', 'aVR', 'aVL', 'aVF'}

ARCHITECTURES = {'cnn_lstm': 'CNN-LSTM', 'resnet': 'ResNet'}
MARKERS       = {'cnn_lstm': 's', 'resnet': 'o'}

# Diagnoses grouped by what the ECG has to show for them.
CLASS_GROUPS = [
    ('Rhythm',                ['NSR', 'AF', 'SB', 'STach', 'PAC']),
    ('Conduction and axis',   ['IAVB', 'RBBB', 'LAnFB', 'LAD']),
    ('ST and T wave',         ['STD', 'TAb']),
]


# Surfaces and ink follow GitHub's own light and dark page colours so the
# figures sit flush in the README. Series colours were checked for colour-blind
# separation against both surfaces.
THEMES = {
    'light': {
        'surface': '#ffffff', 'ink': '#1f2328', 'ink_secondary': '#59636e',
        'muted': '#818b98', 'grid': '#eaeef2', 'axis': '#d1d9e0',
        'band': '#f3f6f9', 'unused': '#d1d9e0',
        'cnn_lstm': '#eb6834', 'resnet': '#2a78d6',
        'worse': '#c42f2b', 'neutral': '#eef0f2', 'better': '#2a78d6',
    },
    'dark': {
        'surface': '#0d1117', 'ink': '#f0f6fc', 'ink_secondary': '#9198a1',
        'muted': '#7d8590', 'grid': '#1f252d', 'axis': '#3d444d',
        'band': '#151b23', 'unused': '#3d444d',
        'cnn_lstm': '#d95926', 'resnet': '#3987e5',
        'worse': '#f2665e', 'neutral': '#262c36', 'better': '#4493f8',
    },
}

# Figures render at 2000 px wide and GitHub shows them at roughly 830 px, so
# widths here are about 2.4x the on-screen size.
DPI        = 200
LINE_WIDTH = 1.7
MARKER     = 8
RING       = 1.8
HAIRLINE   = 0.85

plt.rcParams.update({
    'font.family':      'sans-serif',
    'font.sans-serif':  ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size':        11,
    'axes.titlesize':   12.5,
    'axes.titleweight': 'bold',
    'axes.titlelocation': 'left',
    'axes.titlepad':    12,
})


def load_results() -> dict:
    """Load every per-run result file keyed by `<arch>_<lead-config>`."""

    results_by_run = {}
    for result_path in sorted(RESULTS_DIR.glob("results_*_*-lead.json")):
        with open(result_path) as result_file:
            run_result = json.load(result_file)
        results_by_run[f"{run_result['arch']}_{run_result['lead_config']}"] = run_result
    return results_by_run


def load_mean_lead_importance(arch: str, lead_config: str) -> np.ndarray:
    """Return Integrated Gradients lead shares averaged over all classes, in percent."""

    with open(XAI_DIR / f"lead_importance_{arch}_{lead_config}.json") as xai_file:
        xai_export = json.load(xai_file)
    per_class = xai_export["lead_importance_per_class"].values()
    return 100 * np.mean([class_scores["importance"] for class_scores in per_class], axis=0)


def minus(text: str) -> str:
    """Swap ASCII hyphens for a typographic minus sign in numeric labels."""

    return text.replace("-", "−")


def style_axis(axis, theme: dict, grid_axis: str = "y") -> None:
    """Apply the shared recessive chrome: hairline grid, baseline only, muted ticks."""

    axis.set_facecolor(theme['surface'])
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(theme['axis'])
    axis.spines["bottom"].set_linewidth(HAIRLINE)
    axis.tick_params(colors=theme['ink_secondary'], labelcolor=theme['ink_secondary'],
                     length=0, pad=6)
    if grid_axis:
        axis.grid(axis=grid_axis, color=theme['grid'], linewidth=HAIRLINE)
    axis.set_axisbelow(True)


def save(figure, name: str, theme_name: str) -> None:
    """Write one theme variant, e.g. `docs/assets/lead-reduction-dark.png`."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{name}-{theme_name}.png"
    figure.savefig(output_path, dpi=DPI, facecolor=figure.get_facecolor())
    plt.close(figure)
    print(f"  wrote {output_path.relative_to(PROJECT_ROOT)}")


def series_legend(figure, theme: dict, bars: bool = False, **legend_kwargs) -> None:
    """Add the CNN-LSTM / ResNet key used by every two-series figure."""

    if bars:
        handles = [Patch(facecolor=theme[arch], label=label) for arch, label in ARCHITECTURES.items()]
    else:
        handles = [
            Line2D([], [], color=theme[arch], linewidth=LINE_WIDTH, marker=MARKERS[arch],
                   markersize=MARKER, markeredgecolor=theme['surface'], markeredgewidth=RING,
                   label=label)
            for arch, label in ARCHITECTURES.items()
        ]
    legend = figure.legend(handles=handles, ncol=2, frameon=False, handlelength=2.2,
                           columnspacing=1.6, fontsize=11, **legend_kwargs)
    for text in legend.get_texts():
        text.set_color(theme['ink'])


def plot_lead_reduction(results_by_run: dict, theme_name: str) -> None:
    """Hero figure: macro AUROC and macro F1 as leads are removed, both models."""

    theme = THEMES[theme_name]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), facecolor=theme['surface'])
    figure.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.25, wspace=0.22)

    positions  = np.arange(len(CONFIG_ORDER))
    best_index = CONFIG_ORDER.index('4-lead')
    lead_lists = {
        '12-lead': 'all', '6-lead': 'limb only', '4-lead': 'I II V1 V5',
        '3-lead': 'I II III', '2-lead': 'I II', '1-lead': 'II',
    }

    metrics = [('auroc_macro', 'Macro AUROC', (0.931, 0.967), 0.01),
               ('f1_macro',    'Macro F1',    (0.585, 0.722), 0.02)]

    for axis, (metric_key, metric_name, y_limits, tick_step) in zip(axes, metrics):
        style_axis(axis, theme)
        axis.set_title(metric_name, color=theme['ink'])
        axis.axvspan(best_index - 0.4, best_index + 0.4, color=theme['band'], zorder=0, linewidth=0)
        axis.text(best_index, 1.0, "best reduced set", transform=axis.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=9.5, color=theme['muted'])

        for arch in ARCHITECTURES:
            values = [results_by_run[f"{arch}_{config}"][metric_key] for config in CONFIG_ORDER]
            axis.plot(positions, values, color=theme[arch], linewidth=LINE_WIDTH,
                      marker=MARKERS[arch], markersize=MARKER,
                      markeredgecolor=theme['surface'], markeredgewidth=RING,
                      solid_joinstyle="round", solid_capstyle="round", zorder=3, clip_on=False)

            # Only the 4-lead point is labelled: it is the result the README is about.
            retained = 100 * values[best_index] / values[0]
            above = values[best_index] == max(results_by_run[f"{other}_4-lead"][metric_key]
                                              for other in ARCHITECTURES)
            axis.annotate(f"{retained:.1f}% kept", (best_index, values[best_index]),
                          xytext=(0, 11 if above else -12), textcoords="offset points",
                          ha="center", va="bottom" if above else "top",
                          fontsize=9.5, color=theme['ink'], zorder=4)

        axis.set_ylim(*y_limits)
        axis.yaxis.set_major_locator(MultipleLocator(tick_step))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
        axis.set_xlim(-0.45, len(CONFIG_ORDER) - 0.55)
        axis.set_xticks(positions, [config.split("-")[0] for config in CONFIG_ORDER])
        axis.tick_params(axis="x", labelsize=11.5, labelcolor=theme['ink'])
        for position, config in zip(positions, CONFIG_ORDER):
            axis.text(position, -0.13, lead_lists[config], transform=axis.get_xaxis_transform(),
                      ha="center", va="top", fontsize=8.5, color=theme['muted'])
        axis.set_xlabel("Number of leads", color=theme['ink_secondary'], labelpad=24)

    series_legend(figure, theme, loc="upper right", bbox_to_anchor=(0.985, 0.995))
    figure.text(0.07, 0.035, "Labels give the share of each model's own 12-lead score kept with "
                "4 leads. Held-out test set, 11 diagnoses.", fontsize=9, color=theme['muted'])
    save(figure, "lead-reduction", theme_name)


def plot_lead_sets(results_by_run: dict, theme_name: str) -> None:
    """Explain each lead configuration and how many independent signals it really holds."""

    theme = THEMES[theme_name]
    figure, axis = plt.subplots(figsize=(10, 3.7), facecolor=theme['surface'])
    figure.subplots_adjust(left=0.10, right=0.985, top=0.97, bottom=0.15)
    axis.set_facecolor(theme['surface'])
    axis.axis("off")

    # A small gap separates the six limb leads from the six chest leads.
    lead_x = {lead: index + (0.7 if lead in CHEST_LEADS else 0) for index, lead in enumerate(LEAD_NAMES_12)}
    signal_x  = 13.6
    auroc_x   = {'cnn_lstm': 16.0, 'resnet': 17.8}
    best_row  = CONFIG_ORDER.index('4-lead')

    axis.axhspan(best_row - 0.45, best_row + 0.45, xmin=0, xmax=1, color=theme['band'], linewidth=0)

    for row, config in enumerate(CONFIG_ORDER):
        axis.text(-0.8, row, f"{config.split('-')[0]} lead{'s' if config != '1-lead' else ''}",
                  ha="right", va="center", fontsize=11, color=theme['ink'])
        used = LEAD_CONFIGS[config]
        for lead, x in lead_x.items():
            if lead not in used:
                axis.plot(x, row, "o", markersize=3, color=theme['unused'])
            elif lead in DERIVED_LEADS:
                axis.plot(x, row, "o", markersize=11, markerfacecolor=theme['surface'],
                          markeredgecolor=theme['ink_secondary'], markeredgewidth=1.6)
            else:
                axis.plot(x, row, "o", markersize=11, color=theme['ink'])

        independent = sum(lead not in DERIVED_LEADS for lead in used)
        axis.text(signal_x, row, str(independent), ha="center", va="center",
                  fontsize=12, fontweight="bold", color=theme['ink'])
        for arch, x in auroc_x.items():
            auroc = results_by_run[f"{arch}_{config}"]['auroc_macro']
            axis.text(x, row, f"{auroc:.3f}", ha="center", va="center", fontsize=11,
                      color=theme['ink'])

    header_y = -0.95
    for lead, x in lead_x.items():
        axis.text(x, header_y, lead, ha="center", va="bottom", fontsize=10.5, color=theme['ink_secondary'])
    group_y = -1.75
    for label, first, last in [("Limb leads", 'I', 'aVF'), ("Chest leads", 'V1', 'V6')]:
        axis.plot([lead_x[first] - 0.3, lead_x[last] + 0.3], [group_y + 0.28] * 2,
                  color=theme['axis'], linewidth=HAIRLINE)
        axis.text((lead_x[first] + lead_x[last]) / 2, group_y, label, ha="center", va="bottom",
                  fontsize=10.5, fontweight="bold", color=theme['ink'])
    axis.plot([signal_x - 0.6, signal_x + 0.6], [group_y + 0.28] * 2,
              color=theme['axis'], linewidth=HAIRLINE)
    axis.text(signal_x, group_y, "Signals", ha="center", va="bottom",
              fontsize=10.5, fontweight="bold", color=theme['ink'])
    axis.text(signal_x, header_y, "independent", ha="center", va="bottom",
              fontsize=10.5, color=theme['ink_secondary'])
    axis.plot([auroc_x['cnn_lstm'] - 0.8, auroc_x['resnet'] + 0.8], [group_y + 0.28] * 2,
              color=theme['axis'], linewidth=HAIRLINE)
    axis.text((auroc_x['cnn_lstm'] + auroc_x['resnet']) / 2, group_y, "Macro AUROC",
              ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=theme['ink'])
    for arch, x in auroc_x.items():
        axis.text(x, header_y, ARCHITECTURES[arch], ha="center", va="bottom",
                  fontsize=10.5, color=theme['ink_secondary'])

    axis.set_xlim(-3.0, 18.8)
    axis.set_ylim(len(CONFIG_ORDER) - 0.5, -2.0)

    legend_handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=10, color=theme['ink'],
               label="recorded signal"),
        Line2D([], [], linestyle="none", marker="o", markersize=10, markerfacecolor=theme['surface'],
               markeredgecolor=theme['ink_secondary'], markeredgewidth=1.6,
               label="computed from I and II, adds no new signal"),
        Line2D([], [], linestyle="none", marker="o", markersize=3, color=theme['unused'],
               label="not used"),
    ]
    legend = figure.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.10, 0.0),
                           ncol=3, frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.8)
    for text in legend.get_texts():
        text.set_color(theme['ink_secondary'])
    save(figure, "lead-sets", theme_name)


def cell_text_color(rgb: tuple, theme: dict) -> str:
    """Pick dark or light text for a filled cell from its relative luminance."""

    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
              for channel in rgb[:3]]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return "#1f2328" if luminance > 0.33 else "#ffffff"


def plot_per_class_change(results_by_run: dict, theme_name: str) -> None:
    """Per-diagnosis AUROC change against each model's own 12-lead run."""

    theme = THEMES[theme_name]
    class_names    = [class_name for _, group in CLASS_GROUPS for class_name in group]
    reduced_configs = CONFIG_ORDER[1:]
    colour_map = LinearSegmentedColormap.from_list(
        "change", [theme['worse'], theme['neutral'], theme['better']])
    colour_limit = 7.5

    figure, axes = plt.subplots(2, 1, figsize=(10, 7.2), facecolor=theme['surface'])
    figure.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.17, hspace=0.42)

    # Column positions leave a gap between diagnosis groups.
    column_x, x = [], 0.0
    for _, group in CLASS_GROUPS:
        for _ in group:
            column_x.append(x)
            x += 1
        x += 0.35

    for axis, (arch, arch_label) in zip(axes, ARCHITECTURES.items()):
        style_axis(axis, theme, grid_axis=None)
        axis.spines["bottom"].set_visible(False)
        axis.set_title(arch_label, pad=30, color=theme['ink'])
        baseline = results_by_run[f"{arch}_12-lead"]

        for row, config in enumerate(reduced_configs):
            for class_name, cell_x in zip(class_names, column_x):
                change = 100 * (results_by_run[f"{arch}_{config}"][f"auroc_{class_name}"]
                                - baseline[f"auroc_{class_name}"])
                fill = colour_map((change + colour_limit) / (2 * colour_limit))
                # The surface-coloured edge leaves a thin gap between neighbouring cells.
                axis.add_patch(plt.Rectangle((cell_x - 0.5, row - 0.5), 1, 1, facecolor=fill,
                                             edgecolor=theme['surface'], linewidth=2.2))
                if abs(change) >= 1.0:
                    axis.text(cell_x, row, minus(f"{change:+.1f}"), ha="center", va="center",
                              fontsize=9, color=cell_text_color(fill, theme))

        axis.set_xlim(column_x[0] - 0.5, column_x[-1] + 0.5)
        axis.set_ylim(len(reduced_configs) - 0.5, -0.5)
        axis.set_yticks(range(len(reduced_configs)),
                        [f"{config.split('-')[0]} lead{'s' if config != '1-lead' else ''}"
                         for config in reduced_configs])
        axis.xaxis.tick_top()
        axis.set_xticks(column_x, class_names)
        axis.tick_params(axis="x", labelsize=10, labelcolor=theme['ink'], pad=4)
        axis.tick_params(axis="y", labelsize=10.5, labelcolor=theme['ink_secondary'])

    # Group names sit above the first panel's diagnosis labels.
    top_axis = axes[0]
    start = 0
    for group_name, group in CLASS_GROUPS:
        first_x, last_x = column_x[start], column_x[start + len(group) - 1]
        top_axis.text((first_x + last_x) / 2, -1.55, group_name, ha="center", va="bottom",
                      fontsize=10, color=theme['muted'], transform=top_axis.transData)
        start += len(group)

    colour_axis = figure.add_axes([0.30, 0.075, 0.44, 0.022])
    colour_bar = figure.colorbar(plt.cm.ScalarMappable(cmap=colour_map,
                                 norm=plt.Normalize(-colour_limit, colour_limit)),
                                 cax=colour_axis, orientation="horizontal")
    colour_bar.outline.set_visible(False)
    colour_bar.set_ticks([-6, -4, -2, 0, 2, 4, 6])
    colour_bar.ax.tick_params(colors=theme['ink_secondary'], length=0, labelsize=9.5, pad=4)
    colour_axis.text(-0.02, 0.5, "worse", transform=colour_axis.transAxes, ha="right",
                     va="center", fontsize=10, color=theme['ink_secondary'])
    colour_axis.text(1.02, 0.5, "better", transform=colour_axis.transAxes, ha="left",
                     va="center", fontsize=10, color=theme['ink_secondary'])
    figure.text(0.5, 0.012, "Change in per-diagnosis AUROC versus the same model on all 12 leads "
                "(percentage points). Cells within ±1 point are left unlabelled.",
                ha="center", fontsize=9, color=theme['muted'])
    save(figure, "per-class-change", theme_name)


def plot_lead_importance(theme_name: str) -> None:
    """Integrated Gradients: how each model spreads attribution over its leads."""

    theme = THEMES[theme_name]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=theme['surface'],
                                gridspec_kw={"width_ratios": [12, 4.6]})
    figure.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.17, wspace=0.16)
    bar_width = 0.36

    panels = [('12-lead', "All 12 leads", (0, 17.5), 5), ('4-lead', "4 leads", (0, 37), 10)]
    for axis, (config, title, y_limits, tick_step) in zip(axes, panels):
        style_axis(axis, theme)
        axis.set_title(title, color=theme['ink'])
        leads = LEAD_CONFIGS[config]
        positions = np.arange(len(leads))

        chest_positions = [index for index, lead in enumerate(leads) if lead in CHEST_LEADS]
        axis.axvspan(chest_positions[0] - 0.5, chest_positions[-1] + 0.5, color=theme['band'],
                     zorder=0, linewidth=0)
        axis.text((chest_positions[0] + chest_positions[-1]) / 2, y_limits[1], "chest leads",
                  ha="center", va="top", fontsize=9.5, color=theme['muted'])

        for offset, arch in zip((-bar_width / 2, bar_width / 2), ARCHITECTURES):
            shares = load_mean_lead_importance(arch, config)
            axis.bar(positions + offset, shares, width=bar_width, color=theme[arch],
                     edgecolor=theme['surface'], linewidth=0.9, zorder=2)

        equal_share = 100 / len(leads)
        axis.axhline(equal_share, color=theme['muted'], linewidth=HAIRLINE, zorder=3)

        axis.set_xticks(positions, leads)
        axis.tick_params(axis="x", labelsize=10.5, labelcolor=theme['ink'])
        axis.set_xlim(-0.6, len(leads) - 0.4)
        axis.set_ylim(*y_limits)
        axis.yaxis.set_major_locator(MultipleLocator(tick_step))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))

    series_legend(figure, theme, bars=True, loc="upper right", bbox_to_anchor=(0.985, 0.995))
    figure.text(0.065, 0.025, "Share of Integrated Gradients attribution per lead, averaged over "
                "the 11 diagnoses (50 positive test ECGs each). Grey line: an equal share.",
                fontsize=9, color=theme['muted'])
    save(figure, "lead-importance", theme_name)


def synthetic_ecg(time: np.ndarray) -> np.ndarray:
    """A stylised P-QRS-T trace for the banner. Decorative, not patient data."""

    phase = time % 1.0
    waves = [(0.12, 0.20, 0.028), (-0.10, 0.365, 0.010), (1.00, 0.40, 0.011),
             (-0.24, 0.43, 0.012), (0.30, 0.66, 0.045)]
    return sum(amplitude * np.exp(-((phase - centre) ** 2) / (2 * width ** 2))
               for amplitude, centre, width in waves)


def plot_banner(results_by_run: dict, theme_name: str, name: str = "banner") -> None:
    """Title card used as the README banner and as the repository's social preview."""

    theme = THEMES[theme_name]
    figure = plt.figure(figsize=(6.4, 3.2), facecolor=theme['surface'])
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    accent = theme['cnn_lstm']
    figure.text(0.065, 0.83, "BSc DISSERTATION  ·  2026",
                fontsize=6.6, color=theme['muted'], fontweight="bold")
    figure.text(0.065, 0.64, "How many ECG leads does\na deep model really need?",
                fontsize=17, color=theme['ink'], fontweight="bold", va="center", linespacing=1.15)

    retained = 100 * (results_by_run['cnn_lstm_4-lead']['auroc_macro']
                      / results_by_run['cnn_lstm_12-lead']['auroc_macro'])
    figure.text(0.065, 0.39, f"{retained:.1f}%", fontsize=26, color=theme['ink'],
                fontweight="bold", va="center")
    figure.text(0.33, 0.405, "of 12-lead macro AUROC kept\nwith just 4 leads", fontsize=8.5,
                color=theme['ink_secondary'], va="center", linespacing=1.25)

    figure.text(0.065, 0.235, "PyTorch  ·  35,053 ECGs  ·  12 models  ·  Integrated Gradients",
                fontsize=6.8, color=theme['muted'])

    # A faint ECG-paper grid under a stylised trace along the bottom edge.
    for grid_x in np.arange(0, 1.0001, 0.025):
        axis.plot([grid_x, grid_x], [0, 0.17], color=theme['grid'], linewidth=0.4, zorder=0)
    for grid_y in np.arange(0, 0.1701, 0.025 * 2):
        axis.plot([0, 1], [grid_y, grid_y], color=theme['grid'], linewidth=0.4, zorder=0)
    trace_time = np.linspace(0, 5.2, 3000)
    axis.plot(trace_time / 5.2, 0.045 + 0.10 * synthetic_ecg(trace_time + 0.55), color=accent,
              linewidth=1.3, solid_joinstyle="round", solid_capstyle="round", zorder=2)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{name}-{theme_name}.png"
    figure.savefig(output_path, dpi=DPI, facecolor=theme['surface'])
    plt.close(figure)
    print(f"  wrote {output_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    """Regenerate every README figure in both themes."""

    results_by_run = load_results()
    for theme_name in THEMES:
        plot_banner(results_by_run, theme_name)
        plot_lead_reduction(results_by_run, theme_name)
        plot_lead_sets(results_by_run, theme_name)
        plot_per_class_change(results_by_run, theme_name)
        plot_lead_importance(theme_name)


if __name__ == "__main__":
    main()
