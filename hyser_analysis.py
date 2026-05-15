"""
Hyser 1-DOF analysis.

The script loads per-subject Glow outputs and baseline summaries, then writes
figures and CSV files used in the thesis analysis. Rejection uses deployable
prediction-NLL from nll_pred_test.npy.
"""

import os
import glob
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# Figure style
plt.rcParams.update({
    "font.size":         14,
    "axes.titlesize":    15,
    "axes.labelsize":    15,
    "xtick.labelsize":   13,
    "ytick.labelsize":   13,
    "legend.fontsize":   13,
    "lines.linewidth":   2.6,
    "axes.linewidth":    1.3,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
})
from scipy.stats import friedmanchisquare, wilcoxon

# Paths
RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "/path/to/results_clean")
ANALYSIS_ROOT = os.environ.get("ANALYSIS_ROOT", os.path.join(RESULTS_ROOT, "analysis_outputs"))

GLOW_DIR      = os.path.join(RESULTS_ROOT, "hyser_glow")
BASE_DIR      = os.path.join(RESULTS_ROOT, "hyser_baselines")

GLOW_HTD_DIR  = os.path.join(GLOW_DIR, "HTD")
GLOW_WENG_DIR = os.path.join(GLOW_DIR, "WENG")

LR_HTD_JSON   = os.path.join(BASE_DIR, "summary_lr_HTD.json")
LR_WENG_JSON  = os.path.join(BASE_DIR, "summary_lr_WENG.json")
MLP_HTD_JSON  = os.path.join(BASE_DIR, "summary_mlp_HTD.json")
MLP_WENG_JSON = os.path.join(BASE_DIR, "summary_mlp_WENG.json")

OUT_DIR = os.path.join(ANALYSIS_ROOT, "figures", "hyser")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "statistics"), exist_ok=True)

# Rejection grid
COVERAGE_POINTS  = np.linspace(0.05, 1.0, 20)
REJECTION_POINTS = 1 - COVERAGE_POINTS          # 0 = keep all, 0.95 = keep only 5%
REJ_SORTED       = REJECTION_POINTS[::-1]        # ascending left to right for plotting
N_RANDOM_SEEDS   = 100


# Colours
sns.set_theme(style="ticks", palette="colorblind", font_scale=1.15)
PAL = sns.color_palette("colorblind")

C = {
    "glow_htd":  PAL[0],
    "glow_weng": PAL[1],
    "oracle":    PAL[2],
    "random":    PAL[3],
    "baseline":  "dimgray",
    "lr":        PAL[4],
    "mlp":       PAL[5],
}

# Helpers
def compute_rejection_curve(confidence, abs_errors, coverages,
                            lower_is_confident=True):
    n = len(abs_errors)
    order = np.argsort(confidence) if lower_is_confident \
            else np.argsort(-confidence)
    sorted_errors = abs_errors[order]
    return np.array([sorted_errors[:max(1, int(round(c * n)))].mean()
                     for c in coverages])

def compute_oracle_curve(abs_errors, coverages):
    return compute_rejection_curve(abs_errors, abs_errors, coverages)

def compute_random_curve(abs_errors, coverages, n_seeds=100, seed=42):
    rng = np.random.default_rng(seed)
    curves = [compute_rejection_curve(
                  rng.permutation(len(abs_errors)).astype(float),
                  abs_errors, coverages)
              for _ in range(n_seeds)]
    return np.mean(curves, axis=0)

def mean_std(arr):
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)

def load_glow_subjects(glow_dir):
    """Load per-subject outputs and build rejection/oracle/random curves."""
    subject_dirs = sorted(glob.glob(os.path.join(glow_dir, "subject*")))
    subjects, glow_curves, oracle_curves, random_curves = [], [], [], []
    all_nll_list, all_ae_list = [], []
    all_pred_list, all_y_list = [], []

    for sdir in subject_dirs:
        nll_path  = os.path.join(sdir, "nll_pred_test.npy")
        pred_path = os.path.join(sdir, "pred_test.npy")
        y_path    = os.path.join(sdir, "y_test.npy")
        if not all(os.path.exists(p) for p in [nll_path, pred_path, y_path]):
            print(f"  [SKIP] missing files in {sdir}")
            continue

        nll  = np.load(nll_path).ravel()
        pred = np.load(pred_path)
        y    = np.load(y_path)
        ae = np.mean(np.abs(pred - y), axis=1)

        subjects.append(os.path.basename(sdir))
        glow_curves.append(compute_rejection_curve(nll, ae, COVERAGE_POINTS))
        oracle_curves.append(compute_oracle_curve(ae, COVERAGE_POINTS))
        random_curves.append(compute_random_curve(ae, COVERAGE_POINTS, N_RANDOM_SEEDS))
        all_nll_list.append(nll)
        all_ae_list.append(ae)
        all_pred_list.append(pred)
        all_y_list.append(y)

    return (subjects,
            np.vstack(glow_curves),
            np.vstack(oracle_curves),
            np.vstack(random_curves),
            np.concatenate(all_nll_list),
            np.concatenate(all_ae_list),
            np.vstack(all_pred_list),
            np.vstack(all_y_list))

def load_baseline_per_subject(json_path):
    """Read a baseline summary and return per-subject MAEs."""
    with open(json_path) as f:
        d = json.load(f)
    return np.array(d["per_subject_mae"])

# Load data
print("Loading Glow HTD")
(subj_htd, glow_htd, oracle_htd, random_htd,
 nll_htd, ae_htd,
 pred_htd, y_htd) = load_glow_subjects(GLOW_HTD_DIR)

print("Loading Glow WENG")
(subj_weng, glow_weng, oracle_weng, random_weng,
 nll_weng, ae_weng,
 pred_weng, y_weng) = load_glow_subjects(GLOW_WENG_DIR)

print("Loading baselines")
lr_htd_maes   = load_baseline_per_subject(LR_HTD_JSON)
lr_weng_maes  = load_baseline_per_subject(LR_WENG_JSON)
mlp_htd_maes  = load_baseline_per_subject(MLP_HTD_JSON)
mlp_weng_maes = load_baseline_per_subject(MLP_WENG_JSON)

baselines = {
    "LR HTD": lr_htd_maes,
    "LR WENG": lr_weng_maes,
    "MLP HTD": mlp_htd_maes,
    "MLP WENG": mlp_weng_maes,
}

baseline_means = {name: float(values.mean()) for name, values in baselines.items()}
BEST_BASELINE_NAME = min(baseline_means, key=baseline_means.get)
BEST_BASELINE_VALUES = baselines[BEST_BASELINE_NAME]
BEST_BASELINE_MAE = baseline_means[BEST_BASELINE_NAME]
BEST_BASELINE_LABEL = f"Best baseline — {BEST_BASELINE_NAME}"

n_subj = len(subj_htd)
print(f"Subjects loaded: {n_subj}")
print(f"Best baseline: {BEST_BASELINE_NAME} (mean MAE {BEST_BASELINE_MAE:.5f})")

# Aggregate curves
m_glow_htd,   s_glow_htd   = mean_std(glow_htd)
m_glow_weng,  s_glow_weng  = mean_std(glow_weng)
m_oracle_htd, s_oracle_htd = mean_std(oracle_htd)
m_oracle_weng, s_oracle_weng = mean_std(oracle_weng)
m_random_htd, s_random_htd = mean_std(random_htd)

# Per-subject full-coverage MAE (last point = 100 % coverage)
glow_htd_100  = glow_htd[:, -1]
glow_weng_100 = glow_weng[:, -1]
cov90_idx     = np.argmin(np.abs(COVERAGE_POINTS - 0.90))
glow_htd_90   = glow_htd[:, cov90_idx]
glow_weng_90  = glow_weng[:, cov90_idx]

glow_options = {
    "HTD": {
        "curves": glow_htd,
        "full": glow_htd_100,
        "coverage90": glow_htd_90,
        "subjects": subj_htd,
        "color": C["glow_htd"],
    },
    "WENG": {
        "curves": glow_weng,
        "full": glow_weng_100,
        "coverage90": glow_weng_90,
        "subjects": subj_weng,
        "color": C["glow_weng"],
    },
}

BEST_GLOW_FEATURE = min(glow_options, key=lambda key: float(glow_options[key]["full"].mean()))
BEST_GLOW = glow_options[BEST_GLOW_FEATURE]
print(f"Best Glow feature set: {BEST_GLOW_FEATURE} "
      f"(mean MAE {BEST_GLOW['full'].mean():.5f})")

# Main rejection curve
fig, ax = plt.subplots(figsize=(11, 5.5))

# Reverse curves so the x-axis runs from 0% to 95% rejection.
def rev(arr):
    return arr[::-1]

ax.axhline(BEST_BASELINE_MAE, color=C["baseline"], linestyle="--", linewidth=2.4,
           label=BEST_BASELINE_LABEL, zorder=2)

ax.plot(REJ_SORTED, rev(m_oracle_htd), color=C["oracle"],
        linewidth=2.4, linestyle="-", label="Oracle HTD")
ax.plot(REJ_SORTED, rev(m_oracle_weng), color=C["oracle"],
        linewidth=2.4, linestyle="--", label="Oracle WENG", alpha=0.7)

ax.plot(REJ_SORTED, rev(m_random_htd), color=C["random"],
        linewidth=2.4, linestyle=":", label="Random rejection")
ax.fill_between(REJ_SORTED,
                np.maximum(rev(m_random_htd) - rev(s_random_htd), 0),
                rev(m_random_htd) + rev(s_random_htd),
                alpha=0.10, color=C["random"])

ax.plot(REJ_SORTED, rev(m_glow_htd), color=C["glow_htd"],
        linewidth=3.0, marker="o", markersize=6,
        label="Glow — HTD")
ax.fill_between(REJ_SORTED,
                np.maximum(rev(m_glow_htd) - rev(s_glow_htd), 0),
                rev(m_glow_htd) + rev(s_glow_htd),
                alpha=0.18, color=C["glow_htd"])

ax.plot(REJ_SORTED, rev(m_glow_weng), color=C["glow_weng"],
        linewidth=3.0, marker="s", markersize=6,
        label="Glow — WENG")
ax.fill_between(REJ_SORTED,
                np.maximum(rev(m_glow_weng) - rev(s_glow_weng), 0),
                rev(m_glow_weng) + rev(s_glow_weng),
                alpha=0.18, color=C["glow_weng"])

for rej_mark, ls in [(0.10, "--"), (0.50, ":")]:
    ax.axvline(rej_mark, color="gray", linestyle=ls, linewidth=1.0, alpha=0.6)

label_y = BEST_BASELINE_MAE * 1.04
for rej_mark, label in [(0.10, "10%"), (0.50, "50%")]:
    ax.text(rej_mark + 0.008, label_y, label,
            fontsize=12, color="gray", va="bottom", ha="left")

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("MAE")
ax.set_xlim(-0.02, 1.02)

ax.legend(frameon=False,
          loc="upper left",
          bbox_to_anchor=(1.01, 1),
          borderaxespad=0)

sns.despine(ax=ax)
plt.tight_layout()
p1 = os.path.join(OUT_DIR, "plot1_rejection_curve_main.png")
plt.savefig(p1, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p1)


# Per-subject rejection curves
best_glow_curves = BEST_GLOW["curves"]
best_glow_full = BEST_GLOW["full"]
best_glow_subjects = BEST_GLOW["subjects"]
ranked = np.argsort(best_glow_full)
best_idx = ranked[0]
worst_idx = ranked[-1]
median_idx = ranked[len(ranked) // 2]

fig, ax = plt.subplots(figsize=(11, 5.5))

ax.axhline(BEST_BASELINE_MAE, color=C["baseline"], linestyle="--",
           linewidth=1.8,
           label=f"{BEST_BASELINE_LABEL} (population mean)",
           zorder=2)

for label, idx, color in [
    (f"Best subject ({best_glow_subjects[best_idx]})", best_idx, C["oracle"]),
    (f"Median subject ({best_glow_subjects[median_idx]})", median_idx, BEST_GLOW["color"]),
    (f"Worst subject ({best_glow_subjects[worst_idx]})", worst_idx, C["random"]),
]:
    ax.plot(REJ_SORTED, best_glow_curves[idx][::-1], color=color,
            linewidth=2.0, label=label)

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("MAE")
ax.set_title(f"Per-subject rejection curves — Glow {BEST_GLOW_FEATURE}\n"
             "Best / median / worst subject by full-coverage MAE")
ax.set_xlim(-0.02, 1.02)
ax.legend(frameon=False, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0)
sns.despine(ax=ax)
plt.tight_layout()
p2 = os.path.join(OUT_DIR, "plot2_per_subject_curves.png")
plt.savefig(p2, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p2)


# Calibration: prediction-NLL percentile vs MAE
from scipy.stats import spearmanr

N_BINS = 20
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

def calibration_by_percentile(nll, ae, n_bins=20):
    percent_edges = np.linspace(0, 100, n_bins + 1)

    xs, medians, q25s, q75s, p10s, p90s = [], [], [], [], [], []

    for i in range(n_bins):
        lo = np.percentile(nll, percent_edges[i])
        hi = np.percentile(nll, percent_edges[i + 1])

        if i == n_bins - 1:
            mask = (nll >= lo) & (nll <= hi)
        else:
            mask = (nll >= lo) & (nll < hi)

        if mask.sum() < 5:
            continue

        vals = ae[mask]
        xs.append((percent_edges[i] + percent_edges[i + 1]) / 2)
        medians.append(np.median(vals))
        q25s.append(np.percentile(vals, 25))
        q75s.append(np.percentile(vals, 75))
        p10s.append(np.percentile(vals, 10))
        p90s.append(np.percentile(vals, 90))

    return (
        np.asarray(xs),
        np.asarray(medians),
        np.asarray(q25s),
        np.asarray(q75s),
        np.asarray(p10s),
        np.asarray(p90s),
    )

legend_handles = None
legend_labels = None

for ax, feat_label, panel, nll, ae in [
    (axes[0], "HTD",  "A", nll_htd,  ae_htd),
    (axes[1], "WENG", "B", nll_weng, ae_weng),
]:
    xs, medians, q25s, q75s, p10s, p90s = calibration_by_percentile(
        nll, ae, N_BINS
    )

    color = C["glow_htd"] if feat_label == "HTD" else C["glow_weng"]

    rho, pval = spearmanr(nll, ae)
    p_text = r"$p < 0.001$" if pval < 0.001 else rf"$p = {pval:.3f}$"

    ax.fill_between(
        xs, p10s, p90s,
        alpha=0.16,
        color=color,
        label="10–90th percentile",
    )
    ax.fill_between(
        xs, q25s, q75s,
        alpha=0.32,
        color=color,
        label="IQR",
    )
    ax.plot(
        xs, medians,
        color=color,
        linewidth=2.4,
        marker="o",
        markersize=4.5,
        label="Median",
    )

    ax.set_xlabel("Prediction-NLL percentile\n(lower = more confident)")
    ax.set_ylabel("MAE per sample")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(
        f"({panel}) {feat_label}\n"
        rf"Spearman $\rho = {rho:.2f}$, {p_text}",
        fontsize=14,
    )

    sns.despine(ax=ax)

    if legend_handles is None:
        legend_handles, legend_labels = ax.get_legend_handles_labels()

fig.legend(
    legend_handles,
    legend_labels,
    frameon=False,
    loc="lower center",
    ncol=3,
    bbox_to_anchor=(0.5, -0.02),
)

plt.tight_layout(rect=(0, 0.08, 1, 1))
p3 = os.path.join(OUT_DIR, "plot3_calibration.png")
plt.savefig(p3, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p3)


# Split violin and box plot
violin_data = {
    "LR":   {"HTD": lr_htd_maes,   "WENG": lr_weng_maes},
    "MLP":  {"HTD": mlp_htd_maes,  "WENG": mlp_weng_maes},
    "Glow": {"HTD": glow_htd_100,  "WENG": glow_weng_100},
}
models   = ["LR", "MLP", "Glow"]
htd_col  = C["glow_htd"]
weng_col = C["glow_weng"]
x_pos    = np.arange(len(models))
width    = 0.38

fig, ax = plt.subplots(figsize=(9, 5.5))

for i, model in enumerate(models):
    for side, feat, color, sign in [
        ("HTD",  "HTD",  htd_col,  -1),   # left
        ("WENG", "WENG", weng_col, +1),   # right
    ]:
        data = violin_data[model][feat]
        xc   = x_pos[i] + sign * width / 2

        parts = ax.violinplot(data, positions=[xc], widths=width,
                              showmedians=False, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.45)
            pc.set_edgecolor("none")
            verts = pc.get_paths()[0].vertices
            if sign == -1:
                verts[:, 0] = np.minimum(verts[:, 0], xc)
            else:
                verts[:, 0] = np.maximum(verts[:, 0], xc)

        bp = ax.boxplot(data, positions=[xc], widths=width * 0.35,
                        patch_artist=True,
                        medianprops=dict(color="white", linewidth=2),
                        boxprops=dict(facecolor=color, alpha=0.85,
                                      edgecolor="none"),
                        whiskerprops=dict(color=color, linewidth=1.2),
                        capprops=dict(color=color, linewidth=1.2),
                        flierprops=dict(marker="o", markersize=3,
                                        markerfacecolor=color,
                                        markeredgewidth=0, alpha=0.5),
                        showfliers=True)

legend_handles = [
    mpatches.Patch(facecolor=htd_col,  alpha=0.7, label="HTD (MAV, SSC, ZC, WL)"),
    mpatches.Patch(facecolor=weng_col, alpha=0.7, label="WENG"),
]
ax.legend(handles=legend_handles, frameon=False)

ax.set_xticks(x_pos)
ax.set_xticklabels(models, fontsize=12)
ax.set_ylabel("MAE per subject")
sns.despine(ax=ax)
plt.tight_layout()
p4 = os.path.join(OUT_DIR, "plot4_violin_split.png")
plt.savefig(p4, dpi=300)
plt.close(fig)
print("Saved:", p4)


# Benefit histogram
REJECT_FRAC = 0.10

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

for ax, feat_label, panel, nll, pred, y in [
    (axes[0], "HTD",  "A", nll_htd,  pred_htd,  y_htd),
    (axes[1], "WENG", "B", nll_weng, pred_weng, y_weng),
]:
    n_total    = len(nll)
    n_rejected = max(1, int(round(REJECT_FRAC * n_total)))
    rejected_idx = np.argsort(nll)[-n_rejected:]

    pred_rej   = pred[rejected_idx]
    y_rej      = y[rejected_idx]
    error_pred = np.mean(np.abs(pred_rej - y_rej), axis=1)
    error_zero = np.mean(np.abs(y_rej), axis=1)
    benefit    = error_pred - error_zero

    pct_helps = 100 * np.mean(benefit > 0)
    pct_hurts = 100 * np.mean(benefit < 0)

    bins = np.linspace(benefit.min(), benefit.max(), 60)
    ax.hist(benefit[benefit > 0], bins=bins, color=C["oracle"],
            alpha=0.75, label=f"Scenario 2 — rejection helps ({pct_helps:.0f}%)")
    ax.hist(benefit[benefit < 0], bins=bins, color=C["random"],
            alpha=0.75, label=f"Scenario 1 — rejection hurts ({pct_hurts:.0f}%)")
    ax.axvline(0, color="black", linewidth=1.4, linestyle="--",
               label="Zero (no difference)")
    ax.axvline(np.median(benefit), color="gray", linewidth=1.2,
               linestyle=":", label=f"Median = {np.median(benefit):.4f}")

    ax.set_xlabel("Benefit of rejection\n(error with prediction) − (error if zero)")
    ax.set_ylabel("Count")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    ax.text(0.02, 0.98, f"({panel}) {feat_label}",
            transform=ax.transAxes,
            fontsize=16, fontweight="bold",
            va="top", ha="left")

    sns.despine(ax=ax)

plt.tight_layout()
p5a = os.path.join(OUT_DIR, "plot5a_rejection_benefit_histogram.png")
plt.savefig(p5a, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p5a)


# Prediction error versus zero-fallback error
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

for ax, feat_label, nll, pred, y in [
    (axes[0], "HTD",  nll_htd,  pred_htd,  y_htd),
    (axes[1], "WENG", nll_weng, pred_weng, y_weng),
]:
    n_total    = len(nll)
    n_rejected = max(1, int(round(REJECT_FRAC * n_total)))
    rejected_idx = np.argsort(nll)[-n_rejected:]

    pred_rej   = pred[rejected_idx]
    y_rej      = y[rejected_idx]
    error_pred = np.mean(np.abs(pred_rej - y_rej), axis=1)
    error_zero = np.mean(np.abs(y_rej), axis=1)

    pct_pred_better = 100 * np.mean(error_pred < error_zero)
    pct_zero_better = 100 * np.mean(error_zero < error_pred)

    all_errors = np.concatenate([error_pred, error_zero])
    bins = np.linspace(0, np.percentile(all_errors, 99), 60)

    ax.hist(error_pred, bins=bins, color=C["glow_htd"], alpha=0.60,
            label=f"Error with Glow prediction (better in {pct_pred_better:.0f}% of cases)")
    ax.hist(error_zero, bins=bins, color=C["oracle"], alpha=0.60,
            label=f"Error if predict zero (better in {pct_zero_better:.0f}% of cases)")
    ax.axvline(np.mean(error_pred), color=C["glow_htd"], linewidth=1.8,
               linestyle="--", label=f"Mean pred error = {np.mean(error_pred):.4f}")
    ax.axvline(np.mean(error_zero), color=C["oracle"], linewidth=1.8,
               linestyle="--", label=f"Mean zero error = {np.mean(error_zero):.4f}")

    ax.set_xlabel("MAE per sample")
    ax.set_ylabel("Count")
    ax.set_title(f"Prediction vs zero error — Glow {feat_label}\n"
                 f"Top {int(REJECT_FRAC*100)}% most uncertain samples "
                 f"({n_rejected:,} of {n_total:,})")
    ax.legend(frameon=False, fontsize=8.5)
    sns.despine(ax=ax)

plt.suptitle("For rejected samples: Glow prediction error versus zero-fallback error",
             fontsize=9, color="#595959", y=1.01)
plt.tight_layout()
p5b = os.path.join(OUT_DIR, "plot5b_prediction_vs_zero_histogram.png")
plt.savefig(p5b, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p5b)


# Statistics: best baseline vs best Glow feature set.
print("\nStatistical tests")

cond_labels = [
    f"{BEST_BASELINE_NAME.replace(' ', '_')}_baseline",
    f"Glow_{BEST_GLOW_FEATURE}_100pct",
    f"Glow_{BEST_GLOW_FEATURE}_90pct",
]
conditions = [
    BEST_BASELINE_VALUES,
    BEST_GLOW["full"],
    BEST_GLOW["coverage90"],
]
ALPHA       = 0.05

assert all(len(c) == n_subj for c in conditions), \
    "Mismatch in number of subjects across conditions!"

stat_friedman, p_friedman = friedmanchisquare(*conditions)
friedman_sig = p_friedman < ALPHA

print(f"Friedman test: chi2={stat_friedman:.5f}, p={p_friedman:.6f}")
print(f"Significant at alpha={ALPHA}: {friedman_sig}")

# Rank conditions per subject; rank 1 is lowest MAE.
rank_matrix = np.zeros((n_subj, len(conditions)))
for s in range(n_subj):
    row = np.array([c[s] for c in conditions])
    rank_matrix[s] = row.argsort().argsort() + 1   # 1-indexed ranks
mean_ranks = rank_matrix.mean(axis=0)

print("Mean ranks (lower is better):")
for label, mr in sorted(zip(cond_labels, mean_ranks), key=lambda x: x[1]):
    print(f"  {label:<30}  mean rank = {mr:.5f}")

pairs = [
    (0, 1, f"{cond_labels[0]} vs {cond_labels[1]}"),
    (0, 2, f"{cond_labels[0]} vs {cond_labels[2]}"),
    (1, 2, f"{cond_labels[1]} vs {cond_labels[2]}"),
]

raw_p_list = []
for i, j, label in pairs:
    _, p = wilcoxon(conditions[i], conditions[j])
    raw_p_list.append((p, label, i, j))

raw_p_list.sort(key=lambda x: x[0])
n_tests = len(raw_p_list)

print(f"Holm-corrected pairwise Wilcoxon ({n_tests} comparisons, alpha={ALPHA})")
print(f"  {'Comparison':<50} {'Raw p':>10}  {'Holm p':>10}  {'Sig':>5}")
print("  " + "-"*80)

holm_rows = []
for rank, (p, label, i, j) in enumerate(raw_p_list):
    holm_p = min(p * (n_tests - rank), 1.0)
    sig    = "YES" if holm_p < ALPHA else "no"
    print(f"  {label:<50} {p:>10.6f}  {holm_p:>10.6f}  {sig:>5}")
    holm_rows.append({
        "comparison":       label,
        "condition_A":      cond_labels[i],
        "condition_B":      cond_labels[j],
        "mean_A":           float(np.mean(conditions[i])),
        "std_A":            float(np.std(conditions[i], ddof=1)),
        "mean_B":           float(np.mean(conditions[j])),
        "std_B":            float(np.std(conditions[j], ddof=1)),
        "mean_diff_AminusB":float(np.mean(conditions[i]) - np.mean(conditions[j])),
        "wilcoxon_stat":    float(_),
        "raw_p":            float(p),
        "holm_adjusted_p":  float(holm_p),
        "significant":      holm_p < ALPHA,
    })

summary_rows = []
for label, data, mr in zip(cond_labels, conditions, mean_ranks):
    summary_rows.append({
        "condition":    label,
        "n_subjects":   int(n_subj),
        "mean_mae":     float(np.mean(data)),
        "std_mae":      float(np.std(data, ddof=1)),
        "min_mae":      float(np.min(data)),
        "max_mae":      float(np.max(data)),
        "median_mae":   float(np.median(data)),
        "friedman_mean_rank": float(mr),
    })

op_rows = []
for c_target in [1.0, 0.9, 0.7, 0.5]:
    idx = np.argmin(np.abs(COVERAGE_POINTS - c_target))
    op_rows.append({
        "coverage":         float(c_target),
        "rejected_pct":     float((1 - c_target) * 100),
        "glow_htd_mean":    float(m_glow_htd[idx]),
        "glow_htd_std":     float(s_glow_htd[idx]),
        "glow_weng_mean":   float(m_glow_weng[idx]),
        "glow_weng_std":    float(s_glow_weng[idx]),
        "oracle_mean":      float(m_oracle_htd[idx]),
        "random_mean":      float(m_random_htd[idx]),
        "best_baseline_name": BEST_BASELINE_NAME,
        "best_baseline_mean": BEST_BASELINE_MAE,
    })


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {path}")

stats_dir = os.path.join(OUT_DIR, "statistics")
os.makedirs(stats_dir, exist_ok=True)

# Per-subject values for appendix tables.
per_subject_rows = []
for i, subj in enumerate(subj_htd):
    per_subject_rows.append({
        "subject": subj,
        "lr_htd_mae": float(lr_htd_maes[i]),
        "lr_weng_mae": float(lr_weng_maes[i]),
        "mlp_htd_mae": float(mlp_htd_maes[i]),
        "mlp_weng_mae": float(mlp_weng_maes[i]),
        "glow_htd_100_mae": float(glow_htd_100[i]),
        "glow_htd_90_mae": float(glow_htd_90[i]),
        "glow_weng_100_mae": float(glow_weng_100[i]),
        "glow_weng_90_mae": float(glow_weng_90[i]),
    })
write_csv(os.path.join(stats_dir, "0_per_subject_results.csv"), per_subject_rows)

# 1. Friedman overview
friedman_overview = [{
    "test":                 "Friedman",
    "n_subjects":           n_subj,
    "n_conditions":         len(conditions),
    "conditions":           " | ".join(cond_labels),
    "chi2_statistic":       float(stat_friedman),
    "p_value":              float(p_friedman),
    "significant":          friedman_sig,
    "alpha":                ALPHA,
    "post_hoc":             "Holm-corrected pairwise Wilcoxon",
}]
write_csv(os.path.join(stats_dir, "1_friedman_overview.csv"),   friedman_overview)
write_csv(os.path.join(stats_dir, "2_condition_summary.csv"),   summary_rows)
write_csv(os.path.join(stats_dir, "3_holm_posthoc.csv"),        holm_rows)
write_csv(os.path.join(stats_dir, "4_operating_points.csv"),    op_rows)
write_csv(os.path.join(stats_dir, "5_stac_input.csv"),
          [{l: float(v) for l, v in zip(cond_labels, row)}
           for row in zip(*conditions)])

# Feature-set comparison within Glow.
print("\nFeature-set comparison: Glow HTD vs Glow WENG at full coverage")

_, p_feat = wilcoxon(glow_htd_100, glow_weng_100)
feat_sig  = p_feat < ALPHA
print("Wilcoxon signed-rank test")
print(f"  Glow HTD  mean MAE = {np.mean(glow_htd_100):.5f} ± {np.std(glow_htd_100, ddof=1):.5f}")
print(f"  Glow WENG mean MAE = {np.mean(glow_weng_100):.5f} ± {np.std(glow_weng_100, ddof=1):.5f}")
print(f"  p = {p_feat:.6f}, significant at alpha={ALPHA}: {feat_sig}")
feat_rows = [{
    "test":                 "Wilcoxon signed-rank",
    "condition_A":          "Glow_HTD_100pct",
    "condition_B":          "Glow_WENG_100pct",
    "mean_A":               float(np.mean(glow_htd_100)),
    "std_A":                float(np.std(glow_htd_100, ddof=1)),
    "mean_B":               float(np.mean(glow_weng_100)),
    "std_B":                float(np.std(glow_weng_100, ddof=1)),
    "mean_diff_AminusB":    float(np.mean(glow_htd_100) - np.mean(glow_weng_100)),
    "p_value":              float(p_feat),
    "significant":          feat_sig,
    "alpha":                ALPHA
}]
write_csv(os.path.join(stats_dir, "6_htd_vs_weng_robustness.csv"), feat_rows)

print(f"\nStatistics saved to: {stats_dir}/")
print(f"Plots saved to: {OUT_DIR}/")
