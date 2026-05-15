"""
SGT multi-DOF analysis.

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
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon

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

# Paths
RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "/path/to/results_clean")
ANALYSIS_ROOT = os.environ.get("ANALYSIS_ROOT", os.path.join(RESULTS_ROOT, "analysis_outputs"))
DATASET_DIR = os.environ.get("SGT_DATASET_DIR", "/path/to/sgt")

GLOW_DIR = os.path.join(RESULTS_ROOT, "sgt_glow")
BASE_DIR = os.path.join(RESULTS_ROOT, "sgt_baselines")

GLOW_HTD_DIR  = os.path.join(GLOW_DIR, "HTD")
GLOW_WENG_DIR = os.path.join(GLOW_DIR, "WENG")

LR_HTD_JSON   = os.path.join(BASE_DIR, "summary_lr_HTD.json")
LR_WENG_JSON  = os.path.join(BASE_DIR, "summary_lr_WENG.json")
MLP_HTD_JSON  = os.path.join(BASE_DIR, "summary_mlp_HTD.json")
MLP_WENG_JSON = os.path.join(BASE_DIR, "summary_mlp_WENG.json")

OUT_DIR = os.path.join(ANALYSIS_ROOT, "figures", "sgt")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "statistics"), exist_ok=True)

COVERAGE_POINTS  = np.linspace(0.05, 1.0, 20)
REJECTION_POINTS = 1 - COVERAGE_POINTS
REJ_SORTED       = REJECTION_POINTS[::-1]
N_RANDOM_SEEDS   = 100
REJECT_FRAC      = 0.10   # top 10% most uncertain for histogram
ALPHA            = 0.05

# t-SNE settings
TSNE_PERPLEXITY   = 30
TSNE_N_ITER       = 1000
TSNE_RANDOM_STATE = 42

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
    n     = len(abs_errors)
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

def rev(arr): return arr[::-1]

# Data loading
def load_glow_subjects(glow_dir):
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
        ae   = np.mean(np.abs(pred - y), axis=1)

        subjects.append(os.path.basename(sdir))
        glow_curves.append(compute_rejection_curve(nll, ae, COVERAGE_POINTS))
        oracle_curves.append(compute_oracle_curve(ae, COVERAGE_POINTS))
        random_curves.append(compute_random_curve(ae, COVERAGE_POINTS,
                                                   N_RANDOM_SEEDS))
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
    with open(json_path) as f:
        d = json.load(f)
    return np.array(d["per_subject_mae"])


# Load data
print("Loading Glow HTD")
(subj_htd, glow_htd, oracle_htd, random_htd,
 nll_htd, ae_htd, pred_htd, y_htd) = load_glow_subjects(GLOW_HTD_DIR)

print("Loading Glow WENG")
(subj_weng, glow_weng, oracle_weng, random_weng,
 nll_weng, ae_weng, pred_weng, y_weng) = load_glow_subjects(GLOW_WENG_DIR)

print("Loading baselines")
lr_htd_maes    = load_baseline_per_subject(LR_HTD_JSON)
lr_weng_maes   = load_baseline_per_subject(LR_WENG_JSON)
mlp_htd_maes   = load_baseline_per_subject(MLP_HTD_JSON)
mlp_weng_maes  = load_baseline_per_subject(MLP_WENG_JSON)

# Aggregate curves
m_glow_htd,   s_glow_htd   = mean_std(glow_htd)
m_glow_weng,  s_glow_weng  = mean_std(glow_weng)
m_random_htd, s_random_htd = mean_std(random_htd)

# Pooled oracle curves.
m_oracle_htd  = compute_oracle_curve(ae_htd,  COVERAGE_POINTS)
m_oracle_weng = compute_oracle_curve(ae_weng, COVERAGE_POINTS)

glow_htd_100  = glow_htd[:, -1]
glow_weng_100 = glow_weng[:, -1]
cov90_idx     = np.argmin(np.abs(COVERAGE_POINTS - 0.90))
glow_htd_90   = glow_htd[:, cov90_idx]
glow_weng_90  = glow_weng[:, cov90_idx]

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

baseline_colors = {
    "LR HTD": C["lr"],
    "LR WENG": C["lr"],
    "MLP HTD": C["mlp"],
    "MLP WENG": C["mlp"],
}
BEST_BASELINE_COLOR = baseline_colors[BEST_BASELINE_NAME]

n_subj = len(subj_htd)
print(f"Subjects loaded: {n_subj}")
print(f"Best baseline: {BEST_BASELINE_NAME} (mean MAE {BEST_BASELINE_MAE:.5f})")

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

ax.axhline(BEST_BASELINE_MAE, color=BEST_BASELINE_COLOR, linestyle="--",
           linewidth=2.4, label=BEST_BASELINE_LABEL, zorder=2)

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
label_y = BEST_BASELINE_MAE * 0.98
for rej_mark, label in [(0.10, "10%"), (0.50, "50%")]:
    ax.text(rej_mark + 0.008, label_y, label,
            fontsize=12, color="gray", va="top", ha="left")

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("MAE")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(0, 0.55)
ax.set_yticks(np.arange(0, 0.6, 0.1))
ax.legend(frameon=False, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0)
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
           label=f"{BEST_BASELINE_LABEL} (population mean)", zorder=2)

for label, idx, color in [
    (f"Best subject ({best_glow_subjects[best_idx]})", best_idx, C["oracle"]),
    (f"Median subject ({best_glow_subjects[median_idx]})", median_idx, BEST_GLOW["color"]),
    (f"Worst subject ({best_glow_subjects[worst_idx]})", worst_idx, C["random"]),
]:
    ax.plot(REJ_SORTED, best_glow_curves[idx][::-1], color=color,
            linewidth=2.0, label=label)

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("MAE")
ax.set_title(f"Per-subject rejection curves — Glow HTD  (SGT multi-DOF)\n"
             f"Best / median / worst subject by MAE @ 100% coverage")
ax.set_xlim(-0.02, 1.02)
ax.legend(frameon=False, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0)
sns.despine(ax=ax)
plt.tight_layout()
p2 = os.path.join(OUT_DIR, "plot2_per_subject_curves.png")
plt.savefig(p2, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p2)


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
        label="IQR (25–75th)",
    )
    ax.plot(
        xs, medians,
        color=color,
        linewidth=2.4,
        marker="o",
        markersize=4.5,
        label="Median MAE",
    )

    ax.set_xlabel("Prediction-NLL percentile\n(lower = more confident)")
    ax.set_ylabel("MAE per sample")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(
        f"({panel}) Glow {feat_label}\n"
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

fig, ax = plt.subplots(figsize=(11, 5.5))

for i, model in enumerate(models):
    for side, feat, color, sign in [
        ("HTD",  "HTD",  htd_col,  -1),
        ("WENG", "WENG", weng_col, +1),
    ]:
        data = violin_data[model][feat]
        parts = ax.violinplot(data, positions=[x_pos[i] + sign * width / 2],
                              widths=width, showmedians=False,
                              showextrema=False)
        for pc in parts["bodies"]:
            m = np.mean(pc.get_paths()[0].vertices[:, 0])
            pc.get_paths()[0].vertices[:, 0] = np.clip(
                pc.get_paths()[0].vertices[:, 0],
                m if sign == 1 else -np.inf,
                np.inf if sign == 1 else m
            )
            pc.set_facecolor(color)
            pc.set_alpha(0.6)

        q1, med, q3 = np.percentile(data, [25, 50, 75])
        ax.add_patch(plt.Rectangle(
            (x_pos[i] + sign * width / 2 - width * 0.18, q1),
            width * 0.36, q3 - q1,
            color=color, alpha=0.85, zorder=3
        ))
        ax.hlines(med, x_pos[i] + sign * width / 2 - width * 0.18,
                  x_pos[i] + sign * width / 2 + width * 0.18,
                  colors="white", linewidth=2.0, zorder=4)

        for val in data:
            if val < q1 - 1.5 * (q3 - q1) or val > q3 + 1.5 * (q3 - q1):
                ax.scatter(x_pos[i] + sign * width / 2, val,
                           color=color, s=12, alpha=0.7, zorder=5)

ax.set_xticks(x_pos)
ax.set_xticklabels(models, fontsize=12)
ax.set_ylabel("MAE per subject")
ax.set_title(f"MAE distribution per model and feature set\n"
             f"HTD (left) vs WENG (right) — {n_subj} subjects  (SGT multi-DOF)")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=htd_col,  alpha=0.7, label="HTD (MAV, SSC, ZC, WL)"),
    Patch(facecolor=weng_col, alpha=0.7, label="WENG"),
]
ax.legend(handles=legend_elements, frameon=False, fontsize=10)
sns.despine(ax=ax)
plt.tight_layout()
p4 = os.path.join(OUT_DIR, "plot4_violin_split.png")
plt.savefig(p4, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p4)


# Benefit histogram
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

for ax, feat_label, panel, nll, pred, y in [
    (axes[0], "HTD",  "A", nll_htd,  pred_htd,  y_htd),
    (axes[1], "WENG", "B", nll_weng, pred_weng, y_weng),
]:
    n_total      = len(nll)
    n_rejected   = max(1, int(round(REJECT_FRAC * n_total)))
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

    # Panel label (A) / (B) — top-left of axes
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
    n_total      = len(nll)
    n_rejected   = max(1, int(round(REJECT_FRAC * n_total)))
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
    ax.hist(error_zero, bins=bins, color=C["oracle"],   alpha=0.60,
            label=f"Error if predict zero (better in {pct_zero_better:.0f}% of cases)")
    ax.axvline(np.mean(error_pred), color=C["glow_htd"], linewidth=1.8,
               linestyle="--", label=f"Mean pred error = {np.mean(error_pred):.4f}")
    ax.axvline(np.mean(error_zero), color=C["oracle"],   linewidth=1.8,
               linestyle="--", label=f"Mean zero error = {np.mean(error_zero):.4f}")

    ax.set_xlabel("MAE per sample")
    ax.set_ylabel("Count")
    ax.set_title(f"Prediction vs zero error — Glow {feat_label}  (SGT)\n"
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
print("\n" + "="*60)
print("STATISTICAL TESTS")
print("="*60)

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

assert all(len(c) == n_subj for c in conditions), \
    "Mismatch in number of subjects!"

stat_friedman, p_friedman = friedmanchisquare(*conditions)
friedman_sig = p_friedman < ALPHA
print(f"\nFriedman test:  chi2 = {stat_friedman:.5f},  p = {p_friedman:.6f}")
print(f"  -> {'Significant' if friedman_sig else 'not significant'} at alpha={ALPHA}")

rank_matrix = np.zeros((n_subj, len(conditions)))
for s in range(n_subj):
    row = np.array([c[s] for c in conditions])
    rank_matrix[s] = row.argsort().argsort() + 1
mean_ranks = rank_matrix.mean(axis=0)

print("\nFriedman mean ranks (lower = better):")
for label, mr in sorted(zip(cond_labels, mean_ranks), key=lambda x: x[1]):
    print(f"  {label:<35}  mean rank = {mr:.5f}")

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

print(f"\nHolm-corrected pairwise Wilcoxon ({n_tests} comparisons, alpha={ALPHA}):")
print(f"  {'Comparison':<50} {'Raw p':>10}  {'Holm p':>10}  {'Sig':>5}")
print("  " + "-"*80)

for rank, (p, label, i, j) in enumerate(raw_p_list):
    holm_p = min(p * (n_tests - rank), 1.0)
    sig    = "YES" if holm_p < ALPHA else "no"
    print(f"  {label:<50} {p:>10.6f}  {holm_p:>10.6f}  {sig:>5}")

print("\n" + "="*60)
print("Feature-set comparison: Glow HTD vs Glow WENG at full coverage")
print("="*60)
_, p_htd_weng = wilcoxon(glow_htd_100, glow_weng_100)
print(f"  Glow HTD  mean MAE = {glow_htd_100.mean()*1000:.3f} ± "
      f"{glow_htd_100.std(ddof=1)*1000:.3f} (×10⁻³)")
print(f"  Glow WENG mean MAE = {glow_weng_100.mean()*1000:.3f} ± "
      f"{glow_weng_100.std(ddof=1)*1000:.3f} (×10⁻³)")
print(f"  p = {p_htd_weng:.6f}  ->  "
      f"{'not significant' if p_htd_weng >= ALPHA else 'Significant'} at alpha={ALPHA}")


# Save statistics as CSVs.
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

# Per-subject full-coverage and 90% coverage values for appendix tables.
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

friedman_overview = [{
    "test": "Friedman",
    "n_subjects": int(n_subj),
    "n_conditions": len(conditions),
    "conditions": " | ".join(cond_labels),
    "chi2_statistic": float(stat_friedman),
    "p_value": float(p_friedman),
    "significant": bool(friedman_sig),
    "alpha": ALPHA,
    "post_hoc": "Holm-corrected pairwise Wilcoxon",
}]

summary_rows = []
for label, data, mr in zip(cond_labels, conditions, mean_ranks):
    summary_rows.append({
        "condition": label,
        "n_subjects": int(n_subj),
        "mean_mae": float(np.mean(data)),
        "std_mae": float(np.std(data, ddof=1)),
        "min_mae": float(np.min(data)),
        "max_mae": float(np.max(data)),
        "median_mae": float(np.median(data)),
        "friedman_mean_rank": float(mr),
    })

holm_rows = []
for rank, (p, label, i, j) in enumerate(raw_p_list):
    holm_p = min(p * (n_tests - rank), 1.0)
    holm_rows.append({
        "comparison": label,
        "condition_A": cond_labels[i],
        "condition_B": cond_labels[j],
        "mean_A": float(np.mean(conditions[i])),
        "std_A": float(np.std(conditions[i], ddof=1)),
        "mean_B": float(np.mean(conditions[j])),
        "std_B": float(np.std(conditions[j], ddof=1)),
        "mean_diff_AminusB": float(np.mean(conditions[i]) - np.mean(conditions[j])),
        "raw_p": float(p),
        "holm_adjusted_p": float(holm_p),
        "significant": bool(holm_p < ALPHA),
    })

op_rows = []
for c_target in [1.0, 0.9, 0.7, 0.5]:
    idx = np.argmin(np.abs(COVERAGE_POINTS - c_target))
    op_rows.append({
        "coverage": float(c_target),
        "rejected_pct": float((1 - c_target) * 100),
        "glow_htd_mean": float(m_glow_htd[idx]),
        "glow_htd_std": float(s_glow_htd[idx]),
        "glow_weng_mean": float(m_glow_weng[idx]),
        "glow_weng_std": float(s_glow_weng[idx]),
        "oracle_htd_mean": float(m_oracle_htd[idx]),
        "oracle_weng_mean": float(m_oracle_weng[idx]),
        "random_mean": float(m_random_htd[idx]),
        "best_baseline_name": BEST_BASELINE_NAME,
        "best_baseline_mean": float(BEST_BASELINE_MAE),
    })

feature_rows = [{
    "test": "Wilcoxon signed-rank",
    "condition_A": "Glow_HTD_100pct",
    "condition_B": "Glow_WENG_100pct",
    "mean_A": float(np.mean(glow_htd_100)),
    "std_A": float(np.std(glow_htd_100, ddof=1)),
    "mean_B": float(np.mean(glow_weng_100)),
    "std_B": float(np.std(glow_weng_100, ddof=1)),
    "mean_diff_AminusB": float(np.mean(glow_htd_100) - np.mean(glow_weng_100)),
    "p_value": float(p_htd_weng),
    "significant": bool(p_htd_weng < ALPHA),
    "alpha": ALPHA,
}]

write_csv(os.path.join(stats_dir, "1_friedman_overview.csv"), friedman_overview)
write_csv(os.path.join(stats_dir, "2_condition_summary.csv"), summary_rows)
write_csv(os.path.join(stats_dir, "3_holm_posthoc.csv"), holm_rows)
write_csv(os.path.join(stats_dir, "4_operating_points.csv"), op_rows)
write_csv(os.path.join(stats_dir, "5_htd_vs_weng_robustness.csv"), feature_rows)

print(f"\nAll plots saved to: {OUT_DIR}")


# Scenario-2 rate across rejection rates
REJ_RATES = [1,2,3,4,5,6,7,8,9,10,15,20,25,30,40,50,60,70,80,90,95]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, feat_label, panel, nll, pred, y in [
    (axes[0], "HTD",  "A", nll_htd,  pred_htd,  y_htd),
    (axes[1], "WENG", "B", nll_weng, pred_weng, y_weng),
]:
    pct_s2_list = []
    pct_s1_list = []

    n_total = len(nll)
    for rej_rate in REJ_RATES:
        n_rejected   = max(1, int(round(rej_rate / 100 * n_total)))
        rejected_idx = np.argsort(nll)[-n_rejected:]

        pred_rej   = pred[rejected_idx]
        y_rej      = y[rejected_idx]
        error_pred = np.mean(np.abs(pred_rej - y_rej), axis=1)
        error_zero = np.mean(np.abs(y_rej), axis=1)
        benefit    = error_pred - error_zero

        pct_s2_list.append(100 * np.mean(benefit > 0))
        pct_s1_list.append(100 * np.mean(benefit < 0))

    ax.plot(REJ_RATES, pct_s2_list, color=C["oracle"],
            linewidth=3.0, marker="o", markersize=7,
            label="Scenario 2 — rejection helps")
    ax.plot(REJ_RATES, pct_s1_list, color=C["random"],
            linewidth=3.0, marker="s", markersize=7,
            label="Scenario 1 — rejection hurts")
    ax.axhline(50, color="gray", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xlabel("Rejection rate (%)")
    ax.set_ylabel("% of rejected samples")
    ax.set_xlim(-1, 102)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)

    # Panel label (A) / (B) — top-left of axes
    ax.text(0.02, 0.98, f"({panel}) {feat_label}",
            transform=ax.transAxes,
            fontsize=16, fontweight="bold",
            va="top", ha="left")

    sns.despine(ax=ax)

plt.tight_layout()
p6 = os.path.join(OUT_DIR, "plot6_scenario_vs_rejection_rate.png")
plt.savefig(p6, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p6)


# Helpers for dimensionality-reduction plots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler as SkScaler
from sklearn.manifold import TSNE
from libemg.feature_extractor import FeatureExtractor as _FE

_fe       = _FE()
_FS       = 200
_WIN      = int(_FS * 0.200)
_HOP      = int(_FS * 0.050)
_N_REPS   = 3

def _extract_feats(feature_list, feature_dic, windows):
    out = _fe.extract_features(feature_list, windows,
                               feature_dic=feature_dic,
                               fix_feature_errors=True)
    if isinstance(out, np.ndarray):
        return out.astype(np.float32)
    parts = []
    for f in feature_list:
        a = np.asarray(out[f])
        if a.ndim == 1: a = a.reshape(-1, 1)
        parts.append(a)
    return np.concatenate(parts, axis=1).astype(np.float32)

def _load_test_features(subj_idx, feature_list, feature_dic):
    """Re-extract EMG features from combined-sgt test data."""
    subj_str  = str(subj_idx).zfill(3)
    base_path = os.path.join(DATASET_DIR,
                             f"subject-{subj_str}", "combined-sgt")
    cycles = ['0', '1']
    X_list = []
    for cycle in cycles:
        label_path  = os.path.join(base_path, f"C_{cycle}.txt")
        labels_full = np.loadtxt(label_path, delimiter=",", dtype=np.float32)
        labels_per_rep = labels_full.shape[0] // _N_REPS
        for rep in range(_N_REPS):
            emg_path = os.path.join(base_path, f"C_{cycle}_R_{rep}_emg.csv")
            emg      = np.loadtxt(emg_path, delimiter=",", dtype=np.float32)
            n_samples = emg.shape[0]
            start = 0
            while start + _WIN <= n_samples:
                X_list.append(emg[start:start + _WIN])
                start += _HOP
    windows = np.stack(X_list, axis=0).transpose(0, 2, 1)
    return _extract_feats(feature_list, feature_dic, windows)


def _scatter_with_nll(ax, coords, nll):
    """Clean scatter helper for paper-ready dimensionality-reduction plots."""
    nll_clipped = np.clip(
        nll,
        np.percentile(nll, 2),
        np.percentile(nll, 98)
    )

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=nll_clipped,
        cmap="RdYlGn_r",
        s=2,
        alpha=0.35,
        rasterized=True,
        linewidths=0,
    )

    cbar = plt.colorbar(sc, ax=ax, pad=0.015)
    cbar.set_label("Prediction-NLL", rotation=90)
    cbar.outline.set_linewidth(0.8)

    sns.despine(ax=ax)
    return sc


# PCA of EMG feature space coloured by prediction-NLL
print("\nExtracting EMG features for PCA plot (plot 7)...")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

for ax, feat_label, panel, nll, feature_list, feature_dic in [
    (axes[0], "HTD",  "A", nll_htd,  ["MAV", "SSC", "ZC", "WL"], {}),
    (axes[1], "WENG", "B", nll_weng, ["WENG"], {"WENG_fs": _FS}),
]:
    X_all, nll_all = [], []
    subject_dirs = sorted(glob.glob(os.path.join(
        GLOW_HTD_DIR if feat_label == "HTD" else GLOW_WENG_DIR,
        "subject*"
    )))

    for sdir in subject_dirs:
        nll_s = np.load(os.path.join(sdir, "nll_pred_test.npy")).ravel()
        subj_id = int(os.path.basename(sdir).replace("subject", ""))
        X_s = _load_test_features(subj_id, feature_list, feature_dic)

        n = min(len(nll_s), len(X_s))
        X_all.append(X_s[:n])
        nll_all.append(nll_s[:n])

    X_all = np.vstack(X_all)
    nll_all = np.concatenate(nll_all)

    scaler = SkScaler()
    X_scaled = scaler.fit_transform(X_all)

    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X_scaled)

    var = pca.explained_variance_ratio_ * 100

    _scatter_with_nll(ax, pcs, nll_all)

    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
    ax.text(
        0.02, 0.98,
        f"({panel}) {feat_label}",
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="left",
    )

plt.tight_layout()
p7 = os.path.join(OUT_DIR, "plot7_pca_input_features_nll.png")
plt.savefig(p7, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p7)


# PCA of last coupling block activations coloured by prediction-NLL
act_htd_list,  nll_htd_act  = [], []
act_weng_list, nll_weng_act = [], []

for glow_dir, act_list, nll_list in [
    (GLOW_HTD_DIR,  act_htd_list,  nll_htd_act),
    (GLOW_WENG_DIR, act_weng_list, nll_weng_act),
]:
    subject_dirs = sorted(glob.glob(os.path.join(glow_dir, "subject*")))

    for sdir in subject_dirs:
        act_path = os.path.join(sdir, "act_test.npy")
        nll_path = os.path.join(sdir, "nll_pred_test.npy")

        if not os.path.exists(act_path):
            print(f"  [SKIP] {sdir} — act_test.npy not found. Re-run sgt_glow_regression.py.")
            continue

        act_list.append(np.load(act_path))
        nll_list.append(np.load(nll_path).ravel())

if len(act_htd_list) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for ax, feat_label, panel, act_list, nll_list in [
        (axes[0], "HTD",  "A", act_htd_list,  nll_htd_act),
        (axes[1], "WENG", "B", act_weng_list, nll_weng_act),
    ]:
        if len(act_list) == 0:
            ax.text(
                0.5, 0.5,
                "act_test.npy not found",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        A = np.vstack(act_list)
        nll = np.concatenate(nll_list)

        pca = PCA(n_components=2, random_state=42)
        pcs = pca.fit_transform(A)

        var = pca.explained_variance_ratio_ * 100

        _scatter_with_nll(ax, pcs, nll)

        ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)")
        ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
        ax.text(
            0.02, 0.98,
            f"({panel}) {feat_label}",
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
            va="top",
            ha="left",
        )

    plt.tight_layout()
    p8 = os.path.join(OUT_DIR, "plot8_pca_activations_nll.png")
    plt.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", p8)
else:
    print("Skipping plot 8 — act_test.npy not found. Re-run sgt_glow_regression.py first.")


# t-SNE of EMG feature space coloured by prediction-NLL
print("\nRunning t-SNE on EMG features (plot 9) — this may take a few minutes...")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

for ax, feat_label, panel, nll, feature_list, feature_dic in [
    (axes[0], "HTD",  "A", nll_htd,  ["MAV", "SSC", "ZC", "WL"], {}),
    (axes[1], "WENG", "B", nll_weng, ["WENG"], {"WENG_fs": _FS}),
]:
    X_all, nll_all = [], []
    subject_dirs = sorted(glob.glob(os.path.join(
        GLOW_HTD_DIR if feat_label == "HTD" else GLOW_WENG_DIR,
        "subject*"
    )))

    for sdir in subject_dirs:
        nll_s = np.load(os.path.join(sdir, "nll_pred_test.npy")).ravel()
        subj_id = int(os.path.basename(sdir).replace("subject", ""))
        X_s = _load_test_features(subj_id, feature_list, feature_dic)

        n = min(len(nll_s), len(X_s))
        X_all.append(X_s[:n])
        nll_all.append(nll_s[:n])

    X_all = np.vstack(X_all)
    nll_all = np.concatenate(nll_all)

    scaler = SkScaler()
    X_scaled = scaler.fit_transform(X_all)

    n_pca_pre = min(50, X_scaled.shape[1])
    pca_pre = PCA(n_components=n_pca_pre, random_state=42)
    X_pre = pca_pre.fit_transform(X_scaled)

    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_N_ITER,
        random_state=TSNE_RANDOM_STATE,
        n_jobs=-1,
    )
    emb = tsne.fit_transform(X_pre)

    _scatter_with_nll(ax, emb, nll_all)

    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.text(
        0.02, 0.98,
        f"({panel}) {feat_label}",
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="left",
    )

plt.tight_layout()
p9 = os.path.join(OUT_DIR, "plot9_tsne_input_features_nll.png")
plt.savefig(p9, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p9)


# t-SNE of last coupling block activations coloured by prediction-NLL
if len(act_htd_list) > 0:
    print("\nRunning t-SNE on coupling activations (plot 10) — this may take a few minutes...")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for ax, feat_label, panel, act_list, nll_list in [
        (axes[0], "HTD",  "A", act_htd_list,  nll_htd_act),
        (axes[1], "WENG", "B", act_weng_list, nll_weng_act),
    ]:
        if len(act_list) == 0:
            ax.text(
                0.5, 0.5,
                "act_test.npy not found",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        A = np.vstack(act_list)
        nll = np.concatenate(nll_list)

        n_pca_pre = min(50, A.shape[1])
        pca_pre = PCA(n_components=n_pca_pre, random_state=42)
        A_pre = pca_pre.fit_transform(A)

        tsne = TSNE(
            n_components=2,
            perplexity=TSNE_PERPLEXITY,
            max_iter=TSNE_N_ITER,
            random_state=TSNE_RANDOM_STATE,
            n_jobs=-1,
        )
        emb = tsne.fit_transform(A_pre)

        _scatter_with_nll(ax, emb, nll)

        ax.set_xlabel("t-SNE dim 1")
        ax.set_ylabel("t-SNE dim 2")
        ax.text(
            0.02, 0.98,
            f"({panel}) {feat_label}",
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
            va="top",
            ha="left",
        )

    plt.tight_layout()
    p10 = os.path.join(OUT_DIR, "plot10_tsne_activations_nll.png")
    plt.savefig(p10, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", p10)
else:
    print("Skipping plot 10 — act_test.npy not found. Re-run sgt_glow_regression.py first.")

print(f"\nAll plots saved to: {OUT_DIR}")