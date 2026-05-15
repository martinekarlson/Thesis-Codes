"""
ContinuousTransitions analysis.

The script loads per-subject Glow outputs and baseline summaries, then writes
figures and CSV files used in the thesis analysis. Rejection uses the
NLL-margin score for Glow and MLP WENG outputs for CBR, decision-volatility,
and corrected DCIR baselines.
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

GLOW_DIR = os.path.join(RESULTS_ROOT, "ct_glow")
BASE_DIR = os.path.join(RESULTS_ROOT, "ct_baselines")

GLOW_HTD_DIR  = os.path.join(GLOW_DIR, "HTD")
GLOW_WENG_DIR = os.path.join(GLOW_DIR, "WENG")

LR_HTD_JSON   = os.path.join(BASE_DIR, "summary_lr_HTD.json")
LR_WENG_JSON  = os.path.join(BASE_DIR, "summary_lr_WENG.json")
MLP_HTD_JSON  = os.path.join(BASE_DIR, "summary_mlp_HTD.json")
MLP_WENG_JSON = os.path.join(BASE_DIR, "summary_mlp_WENG.json")
MLP_WENG_DIR  = os.path.join(BASE_DIR, "MLP_WENG")

OUT_DIR = os.path.join(ANALYSIS_ROOT, "figures", "ct")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "statistics"), exist_ok=True)

# Coverage grid
COVERAGE_POINTS  = np.linspace(0.05, 1.0, 20)
REJECTION_POINTS = 1 - COVERAGE_POINTS
REJ_SORTED       = REJECTION_POINTS[::-1]

N_RANDOM_SEEDS = 100
ALPHA          = 0.05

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
    "glow":      PAL[0],
}

# Helpers
def compute_rejection_curve_acc(confidence, correct, coverages,
                                lower_is_confident=True):
    """
    Sort by confidence.
    If lower_is_confident=True, low values are kept first.
    At each coverage level keep the top fraction and compute accuracy.
    Accuracy goes UP as rejection increases.
    """
    n = len(correct)
    confidence = np.asarray(confidence)
    correct = np.asarray(correct)

    order = np.argsort(confidence) if lower_is_confident else np.argsort(-confidence)
    sorted_correct = correct[order]

    return np.array([
        sorted_correct[:max(1, int(round(c * n)))].mean()
        for c in coverages
    ])


def compute_oracle_curve_acc(correct, coverages):
    """Oracle: always reject wrong predictions first."""
    return compute_rejection_curve_acc(
        1 - correct.astype(float),
        correct,
        coverages,
        lower_is_confident=True,
    )


def compute_random_curve_acc(correct, coverages, n_seeds=100, seed=42):
    """Random rejection: average over random orderings."""
    rng = np.random.default_rng(seed)
    curves = [
        compute_rejection_curve_acc(
            rng.permutation(len(correct)).astype(float),
            correct,
            coverages,
            lower_is_confident=True,
        )
        for _ in range(n_seeds)
    ]
    return np.mean(curves, axis=0), np.std(curves, axis=0, ddof=1)


def mean_std(arr):
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)


def rev(arr):
    return arr[::-1]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {path}")


def load_glow_subjects(glow_dir):
    """
    Load per-subject Glow predictions.

    Classification confidence score:
        raw margin = second_best_NLL - winning_NLL

    Larger raw margin = more confident.
    The script stores the negated margin so that lower = more confident,
    matching the convention used for NLL-based rejection curves.
    """
    subject_dirs = sorted(glob.glob(os.path.join(glow_dir, "subject*")))

    subjects = []
    glow_curves = []
    oracle_curves = []
    random_curves_mean = []
    random_curves_std = []

    all_nll_list = []
    all_correct_list = []
    all_pred_list = []
    all_y_list = []

    # Plot-3-specific: keep per-subject values so calibration/ranking
    # can be summarized across subjects rather than pooled samples.
    subject_margin_list = []
    subject_correct_list = []

    for sdir in subject_dirs:
        all_nlls_path = os.path.join(sdir, "all_nlls.npy")
        pred_path     = os.path.join(sdir, "pred_test.npy")
        y_path        = os.path.join(sdir, "y_test.npy")

        if not all(os.path.exists(p) for p in [all_nlls_path, pred_path, y_path]):
            print(f"  [SKIP] missing files in {sdir}")
            continue

        all_nlls = np.load(all_nlls_path)   # shape (N, 7)
        pred     = np.load(pred_path).ravel()
        y        = np.load(y_path).ravel()
        correct  = (pred == y).astype(float)

        sorted_nlls = np.sort(all_nlls, axis=1)
        winning_nll = sorted_nlls[:, 0]
        second_best = sorted_nlls[:, 1]

        # raw margin: large = confident
        # stored margin: lower = confident
        margin = -(second_best - winning_nll)

        subjects.append(os.path.basename(sdir))

        glow_curves.append(
            compute_rejection_curve_acc(margin, correct, COVERAGE_POINTS)
        )
        oracle_curves.append(
            compute_oracle_curve_acc(correct, COVERAGE_POINTS)
        )

        rm, rs = compute_random_curve_acc(correct, COVERAGE_POINTS, N_RANDOM_SEEDS)
        random_curves_mean.append(rm)
        random_curves_std.append(rs)

        all_nll_list.append(margin)
        all_correct_list.append(correct)
        all_pred_list.append(pred)
        all_y_list.append(y)

        subject_margin_list.append(margin)
        subject_correct_list.append(correct)

    return (
        subjects,
        np.vstack(glow_curves),
        np.vstack(oracle_curves),
        np.vstack(random_curves_mean),
        np.vstack(random_curves_std),
        np.concatenate(all_nll_list),
        np.concatenate(all_correct_list),
        np.concatenate(all_pred_list),
        np.concatenate(all_y_list),
        subject_margin_list,
        subject_correct_list,
    )


def load_baseline_per_subject(json_path):
    with open(json_path) as f:
        d = json.load(f)
    return np.array(d["per_subject_acc"])


def compute_decision_volatility_score(pred, K=5):
    """
    Decision-volatility rejection score.

    This is not the full DCIR method. It is the temporal proxy used in the
    submitted paper: samples are ranked by local decision-stream volatility,
    measured as the number of unique predicted classes in a rolling window.

    Higher values indicate more volatility and are rejected earlier.
    """
    pred = np.asarray(pred)
    N = len(pred)
    volatility = np.zeros(N, dtype=float)

    for t in range(N):
        window = pred[max(0, t - K + 1): t + 1]
        volatility[t] = len(set(window.tolist()))

    return volatility


def compute_real_dcir_score(proba, th_min=0.4, th_max=0.989, tau=30):
    """
    Corrected DCIR rejection score.

    DCIR uses:
      - confidence = max softmax probability
      - dynamic rejection threshold that increases when the predicted class changes
        and decays exponentially as the decision stream stabilizes.

    Returns:
      dcir_score: threshold - confidence
                  lower = more confident / keep first
                  higher = less confident / reject earlier
      thresholds: dynamic rejection threshold at each frame
      conf:       max softmax confidence at each frame
      pred:       predicted class at each frame
    """
    proba = np.asarray(proba)

    pred = np.argmax(proba, axis=1)
    conf = np.max(proba, axis=1)

    thresholds = np.zeros_like(conf, dtype=float)

    frames_since_change = 0
    prev_pred = pred[0]

    for i in range(len(pred)):
        if i == 0:
            frames_since_change = 0
        elif pred[i] != prev_pred:
            frames_since_change = 0
        else:
            frames_since_change += 1

        thresholds[i] = th_min + (th_max - th_min) * np.exp(
            -frames_since_change / tau
        )

        prev_pred = pred[i]

    dcir_score = thresholds - conf
    return dcir_score, thresholds, conf, pred


def load_mlp_rejection_subjects(mlp_dir, method="CBR"):
    """
    Load MLP predictions/probabilities and compute rejection curves.

    method:
      'CBR'  uses max softmax probability as confidence.
      'VOL'  uses a rolling decision-volatility proxy.
      'DCIR' uses the corrected dynamic-threshold DCIR rule.
    """
    subject_dirs = sorted(glob.glob(os.path.join(mlp_dir, "subject*")))
    curves = []

    for sdir in subject_dirs:
        pred_path  = os.path.join(sdir, "pred_test.npy")
        y_path     = os.path.join(sdir, "y_test.npy")
        proba_path = os.path.join(sdir, "proba_test.npy")

        if not all(os.path.exists(p) for p in [pred_path, y_path, proba_path]):
            print(f"  [SKIP] missing MLP files in {sdir}")
            continue

        pred    = np.load(pred_path).ravel()
        y       = np.load(y_path).ravel()
        proba   = np.load(proba_path)
        correct = (pred == y).astype(float)

        if method == "CBR":
            confidence = -proba.max(axis=1)  # lower = more confident

        elif method == "VOL":
            confidence = compute_decision_volatility_score(pred, K=5)
            # lower = less volatile = more confident

        elif method == "DCIR":
            confidence, _, _, _ = compute_real_dcir_score(
                proba,
                th_min=0.4,
                th_max=0.989,
                tau=30,
            )

        else:
            raise ValueError(f"Unknown method: {method}")

        curves.append(
            compute_rejection_curve_acc(
                confidence,
                correct,
                COVERAGE_POINTS,
                lower_is_confident=True,
            )
        )

    return np.vstack(curves)


# Load data
print("Loading Glow HTD ...")
(
    subj_htd,
    glow_htd,
    oracle_htd,
    random_htd_mean,
    random_htd_std,
    nll_htd,
    correct_htd,
    pred_htd,
    y_htd,
    margin_htd_subjects,
    correct_htd_subjects,
) = load_glow_subjects(GLOW_HTD_DIR)

print("Loading Glow WENG ...")
(
    subj_weng,
    glow_weng,
    oracle_weng,
    random_weng_mean,
    random_weng_std,
    nll_weng,
    correct_weng,
    pred_weng,
    y_weng,
    margin_weng_subjects,
    correct_weng_subjects,
) = load_glow_subjects(GLOW_WENG_DIR)

print("Loading baselines ...")
lr_htd_accs   = load_baseline_per_subject(LR_HTD_JSON)
lr_weng_accs  = load_baseline_per_subject(LR_WENG_JSON)
mlp_htd_accs  = load_baseline_per_subject(MLP_HTD_JSON)
mlp_weng_accs = load_baseline_per_subject(MLP_WENG_JSON)

baselines = {
    "LR HTD": lr_htd_accs,
    "LR WENG": lr_weng_accs,
    "MLP HTD": mlp_htd_accs,
    "MLP WENG": mlp_weng_accs,
}
baseline_means = {name: float(values.mean()) for name, values in baselines.items()}
BEST_BASELINE_NAME = max(baseline_means, key=baseline_means.get)
BEST_BASELINE_VALUES = baselines[BEST_BASELINE_NAME]
BEST_BASELINE_ACC = baseline_means[BEST_BASELINE_NAME]
BEST_BASELINE_LABEL = f"Best baseline — {BEST_BASELINE_NAME}"

print("Computing CBR, decision-volatility, and corrected DCIR rejection curves")
cbr_curves  = load_mlp_rejection_subjects(MLP_WENG_DIR, method="CBR")
vol_curves  = load_mlp_rejection_subjects(MLP_WENG_DIR, method="VOL")
dcir_curves = load_mlp_rejection_subjects(MLP_WENG_DIR, method="DCIR")

m_cbr,  s_cbr  = mean_std(cbr_curves)
m_vol,  s_vol  = mean_std(vol_curves)
m_dcir, s_dcir = mean_std(dcir_curves)

n_subj = len(subj_htd)

# Aggregate curves
m_glow_htd,    s_glow_htd    = mean_std(glow_htd)
m_glow_weng,   s_glow_weng   = mean_std(glow_weng)
m_oracle_htd,  s_oracle_htd  = mean_std(oracle_htd)
m_oracle_weng, s_oracle_weng = mean_std(oracle_weng)

m_random_htd = random_htd_mean.mean(axis=0)
s_random_htd = random_htd_mean.std(axis=0, ddof=1)

# Per-subject full-coverage accuracy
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
BEST_GLOW_FEATURE = max(glow_options, key=lambda key: float(glow_options[key]["full"].mean()))
BEST_GLOW = glow_options[BEST_GLOW_FEATURE]

print(f"Subjects loaded: {n_subj}")
print(f"Best baseline: {BEST_BASELINE_NAME} (mean accuracy {BEST_BASELINE_ACC:.5f})")
print(f"Best Glow feature set: {BEST_GLOW_FEATURE} "
      f"(mean accuracy {BEST_GLOW['full'].mean():.5f})")

# Main rejection curve
fig, ax = plt.subplots(figsize=(11, 5.5))

ax.axhline(
    BEST_BASELINE_ACC,
    color=C["baseline"],
    linestyle="--",
    linewidth=1.8,
    label=BEST_BASELINE_LABEL,
    zorder=2,
)

ax.plot(
    REJ_SORTED,
    rev(m_cbr),
    color=C["mlp"],
    linewidth=2.0,
    linestyle="--",
    marker="^",
    markersize=4,
    label="MLP WENG + CBR",
)

ax.plot(
    REJ_SORTED,
    rev(m_vol),
    color="saddlebrown",
    linewidth=2.0,
    linestyle=":",
    marker="D",
    markersize=4,
    label="MLP WENG + decision volatility",
)

ax.plot(
    REJ_SORTED,
    rev(m_dcir),
    color="black",
    linewidth=2.0,
    linestyle="--",
    marker="x",
    markersize=5,
    label="MLP WENG + DCIR",
)

ax.plot(
    REJ_SORTED,
    rev(m_oracle_htd),
    color=C["oracle"],
    linewidth=2.4,
    linestyle="-",
    label="Oracle HTD",
)
ax.plot(
    REJ_SORTED,
    rev(m_oracle_weng),
    color=C["oracle"],
    linewidth=2.4,
    linestyle="--",
    label="Oracle WENG",
    alpha=0.7,
)

ax.plot(
    REJ_SORTED,
    rev(m_random_htd),
    color=C["random"],
    linewidth=1.4,
    linestyle=":",
    label="Random rejection",
)

ax.plot(
    REJ_SORTED,
    rev(m_glow_htd),
    color=C["glow_htd"],
    linewidth=3.0,
    marker="o",
    markersize=6,
    label="Glow — HTD",
)
ax.fill_between(
    REJ_SORTED,
    np.maximum(rev(m_glow_htd) - rev(s_glow_htd), 0),
    np.minimum(rev(m_glow_htd) + rev(s_glow_htd), 1),
    alpha=0.12,
    color=C["glow_htd"],
)

ax.plot(
    REJ_SORTED,
    rev(m_glow_weng),
    color=C["glow_weng"],
    linewidth=3.0,
    marker="s",
    markersize=6,
    label="Glow — WENG",
)
ax.fill_between(
    REJ_SORTED,
    np.maximum(rev(m_glow_weng) - rev(s_glow_weng), 0),
    np.minimum(rev(m_glow_weng) + rev(s_glow_weng), 1),
    alpha=0.12,
    color=C["glow_weng"],
)

for rej_mark, ls in [(0.10, "--"), (0.50, ":")]:
    ax.axvline(rej_mark, color="gray", linestyle=ls, linewidth=1.0, alpha=0.6)

for rej_mark, label in [(0.10, "10%"), (0.50, "50%")]:
    ax.text(
        rej_mark + 0.008,
        0.03,
        label,
        fontsize=12,
        color="gray",
        va="bottom",
        ha="left",
        transform=ax.get_xaxis_transform(),
    )

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("Accuracy")
ax.set_ylim(bottom=max(0, m_glow_htd.min() - 0.05))
ax.set_xlim(-0.02, 1.02)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
sns.despine(ax=ax)

plt.tight_layout()
p1 = os.path.join(OUT_DIR, "plot1_rejection_curve_main.png")
plt.savefig(p1, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p1)


# --- PLOT 1b — Temporal/classification rejection baselines only ---
fig, ax = plt.subplots(figsize=(9, 5))

ax.axhline(
    BEST_BASELINE_ACC,
    color=C["baseline"],
    linestyle="--",
    linewidth=1.8,
    label=BEST_BASELINE_LABEL,
    zorder=2,
)

ax.plot(
    REJ_SORTED,
    rev(m_cbr),
    color=C["mlp"],
    linewidth=2.2,
    linestyle="--",
    marker="^",
    markersize=4,
    label="CBR",
)

ax.plot(
    REJ_SORTED,
    rev(m_vol),
    color="saddlebrown",
    linewidth=2.2,
    linestyle=":",
    marker="D",
    markersize=4,
    label="Decision-volatility proxy",
)

ax.plot(
    REJ_SORTED,
    rev(m_dcir),
    color="black",
    linewidth=2.2,
    linestyle="--",
    marker="x",
    markersize=5,
    label="DCIR",
)

ax.plot(
    REJ_SORTED,
    rev(m_glow_weng),
    color=C["glow_weng"],
    linewidth=2.6,
    marker="s",
    markersize=5,
    label="Glow WENG",
)

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("Accuracy")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(bottom=max(0, min(m_cbr.min(), m_vol.min(), m_dcir.min(), m_glow_weng.min()) - 0.05))
ax.legend(frameon=False)
sns.despine(ax=ax)

plt.tight_layout()
p1b = os.path.join(OUT_DIR, "plot1b_temporal_baselines.png")
plt.savefig(p1b, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p1b)


# Per-subject rejection curves
best_glow_curves = BEST_GLOW["curves"]
best_glow_full = BEST_GLOW["full"]
best_glow_subjects = BEST_GLOW["subjects"]
ranked = np.argsort(best_glow_full)
worst_idx = ranked[0]
median_idx = ranked[len(ranked) // 2]
best_idx = ranked[-1]

fig, ax = plt.subplots(figsize=(11, 5.5))

ax.axhline(
    BEST_BASELINE_ACC,
    color=C["baseline"],
    linestyle="--",
    linewidth=1.8,
    label=f"{BEST_BASELINE_LABEL} (population mean)",
    zorder=2,
)

for label, idx, color in [
    (f"Best subject ({best_glow_subjects[best_idx]})", best_idx, C["oracle"]),
    (f"Median subject ({best_glow_subjects[median_idx]})", median_idx, BEST_GLOW["color"]),
    (f"Worst subject ({best_glow_subjects[worst_idx]})", worst_idx, C["random"]),
]:
    ax.plot(REJ_SORTED, best_glow_curves[idx][::-1], color=color,
            linewidth=2.0, label=label)

ax.set_xlabel("Fraction rejected (0 = keep all,  1 = reject all)")
ax.set_ylabel("Accuracy")
ax.set_title(f"Per-subject rejection curves — Glow {BEST_GLOW_FEATURE}\n"
             "Best / median / worst subject by full-coverage accuracy")
ax.legend(frameon=False, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0)
sns.despine(ax=ax)

plt.tight_layout()
p2 = os.path.join(OUT_DIR, "plot2_per_subject_curves.png")
plt.savefig(p2, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p2)


# --- PLOT 3 — Calibration: error rate vs NLL-margin percentile ---
N_BINS = 20
percentiles = np.linspace(0, 100, N_BINS + 1)
bin_centers_pct = (percentiles[:-1] + percentiles[1:]) / 2

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, feat_label, panel, margin_subjects, correct_subjects in [
    (axes[0], "HTD",  "A", margin_htd_subjects,  correct_htd_subjects),
    (axes[1], "WENG", "B", margin_weng_subjects, correct_weng_subjects),
]:
    subject_bin_errors = []

    for margin, correct in zip(margin_subjects, correct_subjects):
        order = np.argsort(margin)  # low = most confident
        sorted_correct = correct[order]

        chunks = np.array_split(np.arange(len(sorted_correct)), N_BINS)

        errors = []
        for chunk in chunks:
            if len(chunk) < 5:
                errors.append(np.nan)
            else:
                errors.append(1.0 - sorted_correct[chunk].mean())

        subject_bin_errors.append(errors)

    subject_bin_errors = np.array(subject_bin_errors, dtype=float)

    medians = np.nanmedian(subject_bin_errors, axis=0)
    q25s    = np.nanpercentile(subject_bin_errors, 25, axis=0)
    q75s    = np.nanpercentile(subject_bin_errors, 75, axis=0)
    p10s    = np.nanpercentile(subject_bin_errors, 10, axis=0)
    p90s    = np.nanpercentile(subject_bin_errors, 90, axis=0)

    color = C["glow_htd"] if feat_label == "HTD" else C["glow_weng"]

    ax.fill_between(
        bin_centers_pct,
        p10s,
        p90s,
        alpha=0.18,
        color=color,
        label="10–90th percentile",
    )
    ax.fill_between(
        bin_centers_pct,
        q25s,
        q75s,
        alpha=0.35,
        color=color,
        label="IQR",
    )
    ax.plot(
        bin_centers_pct,
        medians,
        color=color,
        linewidth=3.0,
        marker="o",
        markersize=6,
        label="Median",
    )

    ax.set_xlabel("NLL-margin percentile (low = most confident)")
    ax.set_ylabel("Error rate")
    ax.set_title(f"({panel}) {feat_label}")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    sns.despine(ax=ax)

plt.tight_layout()
p3 = os.path.join(OUT_DIR, "plot3_calibration.png")
plt.savefig(p3, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p3)


# --- PLOT 3b — Raw NLL-margin vs error rate ---
N_BINS = 20

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, feat_label, panel, margin_subjects, correct_subjects in [
    (axes[0], "HTD",  "A", margin_htd_subjects,  correct_htd_subjects),
    (axes[1], "WENG", "B", margin_weng_subjects, correct_weng_subjects),
]:
    subject_bin_errors = []
    subject_bin_x = []

    for margin, correct in zip(margin_subjects, correct_subjects):
        order = np.argsort(margin)  # low = most confident
        sorted_margin = margin[order]
        sorted_correct = correct[order]

        chunks = np.array_split(np.arange(len(sorted_correct)), N_BINS)

        x_vals = []
        errors = []

        for chunk in chunks:
            if len(chunk) < 5:
                x_vals.append(np.nan)
                errors.append(np.nan)
            else:
                x_vals.append(np.median(sorted_margin[chunk]))
                errors.append(1.0 - sorted_correct[chunk].mean())

        subject_bin_x.append(x_vals)
        subject_bin_errors.append(errors)

    subject_bin_x = np.array(subject_bin_x, dtype=float)
    subject_bin_errors = np.array(subject_bin_errors, dtype=float)

    x_median = np.nanmedian(subject_bin_x, axis=0)
    medians  = np.nanmedian(subject_bin_errors, axis=0)
    q25s     = np.nanpercentile(subject_bin_errors, 25, axis=0)
    q75s     = np.nanpercentile(subject_bin_errors, 75, axis=0)
    p10s     = np.nanpercentile(subject_bin_errors, 10, axis=0)
    p90s     = np.nanpercentile(subject_bin_errors, 90, axis=0)

    color = C["glow_htd"] if feat_label == "HTD" else C["glow_weng"]

    ax.fill_between(x_median, p10s, p90s,
                    alpha=0.18, color=color, label="10–90th percentile")
    ax.fill_between(x_median, q25s, q75s,
                    alpha=0.35, color=color, label="IQR")
    ax.plot(x_median, medians, color=color,
            linewidth=3.0, marker="o", markersize=6, label="Median")

    ax.set_xlabel("Raw NLL margin (more negative = more confident)")
    ax.set_ylabel("Error rate")
    ax.set_title(f"({panel}) {feat_label}")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    sns.despine(ax=ax)

plt.tight_layout()
p3b = os.path.join(OUT_DIR, "plot3b_calibration_raw_margin.png")
plt.savefig(p3b, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p3b)


# --- PLOT 4 — Split violin + box plot ---
models    = ["LR", "MLP", "Glow"]
htd_data  = [lr_htd_accs,  mlp_htd_accs,  glow_htd_100]
weng_data = [lr_weng_accs, mlp_weng_accs, glow_weng_100]

htd_col  = C["glow_htd"]
weng_col = C["glow_weng"]

fig, ax = plt.subplots(figsize=(10, 6))
spacing = 1.2
x_pos   = np.arange(len(models)) * spacing
offset  = 0.18

for i, (model, htd, weng) in enumerate(zip(models, htd_data, weng_data)):
    for data, col, side, off in [
        (htd,  htd_col,  "left",  -offset),
        (weng, weng_col, "right", +offset),
    ]:
        vp = ax.violinplot(data, positions=[x_pos[i] + off],
                           widths=0.32, showextrema=False)

        for body in vp["bodies"]:
            body.set_facecolor(col)
            body.set_alpha(0.45)
            m = body.get_paths()[0].vertices[:, 0].mean()

            if side == "left":
                body.get_paths()[0].vertices[:, 0] = np.clip(
                    body.get_paths()[0].vertices[:, 0], -np.inf, m)
            else:
                body.get_paths()[0].vertices[:, 0] = np.clip(
                    body.get_paths()[0].vertices[:, 0], m, np.inf)

        ax.boxplot(
            data,
            positions=[x_pos[i] + off],
            widths=0.12,
            patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            boxprops=dict(facecolor=col, alpha=0.85, edgecolor="none"),
            whiskerprops=dict(color=col, linewidth=1.2),
            capprops=dict(color=col, linewidth=1.2),
            flierprops=dict(marker="o", markersize=3,
                            markerfacecolor=col,
                            markeredgewidth=0, alpha=0.5),
            showfliers=True,
        )

legend_handles = [
    mpatches.Patch(facecolor=htd_col,  alpha=0.7, label="HTD (MAV, SSC, ZC, WL)"),
    mpatches.Patch(facecolor=weng_col, alpha=0.7, label="WENG"),
]

ax.legend(handles=legend_handles, frameon=False)
ax.set_xticks(x_pos)
ax.set_xticklabels(models, fontsize=12)
ax.set_ylabel("Accuracy per subject")
ax.set_title("Accuracy distribution per model and feature set\n"
             "HTD (left) vs WENG (right) — 43 subjects")
sns.despine(ax=ax)

plt.tight_layout()
p4 = os.path.join(OUT_DIR, "plot4_violin_split.png")
plt.savefig(p4, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", p4)


# --- STATS — Friedman test + Holm post-hoc ---
print("\n" + "="*60)
print("STATISTICAL TESTS")
print("="*60)

best_glow_100 = BEST_GLOW["full"]
best_glow_90 = BEST_GLOW["coverage90"]
best_glow_feat = BEST_GLOW_FEATURE

cond_labels = [
    f"{BEST_BASELINE_NAME.replace(' ', '_')}_baseline",
    f"Glow_{best_glow_feat}_100pct",
    f"Glow_{best_glow_feat}_90pct",
]
conditions = [BEST_BASELINE_VALUES, best_glow_100, best_glow_90]

assert all(len(c) == n_subj for c in conditions), "Mismatch in number of subjects!"

stat_friedman, p_friedman = friedmanchisquare(*conditions)
friedman_sig = p_friedman < ALPHA

print(f"\nFriedman test:  chi2 = {stat_friedman:.5f},  p = {p_friedman:.6f}")
print(f"  -> {'Significant' if friedman_sig else 'NOT significant'} at alpha={ALPHA}")

rank_matrix = np.zeros((n_subj, len(conditions)))

for s in range(n_subj):
    row = np.array([c[s] for c in conditions])
    rank_matrix[s] = row.argsort()[::-1].argsort() + 1  # higher acc = better rank

mean_ranks = rank_matrix.mean(axis=0)

print("\nFriedman mean ranks (lower = better):")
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

print(f"\nHolm-corrected pairwise Wilcoxon ({n_tests} comparisons, alpha={ALPHA}):")
print(f"  {'Comparison':<50} {'Raw p':>10}  {'Holm p':>10}  {'Sig':>5}")
print("  " + "-"*80)

holm_rows = []

for rank, (p, label, i, j) in enumerate(raw_p_list):
    holm_p = min(p * (n_tests - rank), 1.0)
    sig = "YES" if holm_p < ALPHA else "no"

    print(f"  {label:<50} {p:>10.6f}  {holm_p:>10.6f}  {sig:>5}")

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
        "significant": holm_p < ALPHA,
    })

summary_rows = []

for label, data, mr in zip(cond_labels, conditions, mean_ranks):
    summary_rows.append({
        "condition": label,
        "n_subjects": int(n_subj),
        "mean_accuracy": float(np.mean(data)),
        "std_accuracy": float(np.std(data, ddof=1)),
        "min_accuracy": float(np.min(data)),
        "max_accuracy": float(np.max(data)),
        "median_accuracy": float(np.median(data)),
        "friedman_mean_rank": float(mr),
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
        "cbr_mean": float(m_cbr[idx]),
        "cbr_std": float(s_cbr[idx]),
        "vol_mean": float(m_vol[idx]),
        "vol_std": float(s_vol[idx]),
        "dcir_mean": float(m_dcir[idx]),
        "dcir_std": float(s_dcir[idx]),
        "oracle_htd_mean": float(m_oracle_htd[idx]),
        "oracle_weng_mean": float(m_oracle_weng[idx]),
        "random_mean": float(m_random_htd[idx]),
        "best_baseline_name": BEST_BASELINE_NAME,
        "best_baseline_mean": BEST_BASELINE_ACC,
    })

# HTD vs WENG Wilcoxon for Glow
_, p_feat = wilcoxon(glow_htd_100, glow_weng_100)
feat_sig = p_feat < ALPHA

print(f"\n{'='*60}")
print("FEATURE SET ROBUSTNESS — Glow HTD vs Glow WENG @ 100% coverage")
print(f"{'='*60}")
print(f"  Glow HTD  mean acc = {np.mean(glow_htd_100)*100:.2f}% ± {np.std(glow_htd_100, ddof=1)*100:.2f}%")
print(f"  Glow WENG mean acc = {np.mean(glow_weng_100)*100:.2f}% ± {np.std(glow_weng_100, ddof=1)*100:.2f}%")
print(f"  p = {p_feat:.6f}  ->  {'SIGNIFICANT' if feat_sig else 'NOT significant'} at alpha={ALPHA}")

feat_rows = [{
    "test": "Wilcoxon signed-rank",
    "condition_A": "Glow_HTD_100pct",
    "condition_B": "Glow_WENG_100pct",
    "mean_A": float(np.mean(glow_htd_100)),
    "std_A": float(np.std(glow_htd_100, ddof=1)),
    "mean_B": float(np.mean(glow_weng_100)),
    "std_B": float(np.std(glow_weng_100, ddof=1)),
    "p_value": float(p_feat),
    "significant": feat_sig,
    "alpha": ALPHA,
}]


# --- Stats: Glow vs CBR/VOL/DCIR at fixed rejection rates ---
print("\n" + "="*60)
print("Glow vs CBR / VOL / DCIR at fixed rejection rates")
print("="*60)

glow_curve = glow_weng if best_glow_feat == "WENG" else glow_htd

method_curves = {
    "CBR":  cbr_curves,
    "VOL":  vol_curves,
    "DCIR": dcir_curves,
}

rej_targets = [0.10, 0.25, 0.50, 0.90]
method_comparison_rows = []

for rej_target in rej_targets:
    coverage_target = 1.0 - rej_target
    idx = np.argmin(np.abs(COVERAGE_POINTS - coverage_target))

    glow_at_rej = glow_curve[:, idx]

    for method_name, method_curve in method_curves.items():
        method_at_rej = method_curve[:, idx]
        diff = glow_at_rej - method_at_rej

        try:
            _, p = wilcoxon(glow_at_rej, method_at_rej)
        except ValueError:
            p = 1.0

        direction = "Glow higher" if diff.mean() > 0 else "method higher"

        print(
            f"  reject {rej_target*100:.0f}%   Glow vs {method_name:<5}"
            f"   Glow = {glow_at_rej.mean():.4f}"
            f"   {method_name} = {method_at_rej.mean():.4f}"
            f"   mean diff = {diff.mean():+.4f}"
            f"   p = {p:.4f}"
            f"   ({direction})"
        )

        method_comparison_rows.append({
            "rejection_rate": float(rej_target),
            "coverage": float(coverage_target),
            "method": method_name,
            "glow_mean": float(glow_at_rej.mean()),
            "glow_std": float(glow_at_rej.std(ddof=1)),
            "method_mean": float(method_at_rej.mean()),
            "method_std": float(method_at_rej.std(ddof=1)),
            "mean_diff_glow_minus_method": float(diff.mean()),
            "wilcoxon_p": float(p),
            "direction": direction,
        })


# --- Save statistics CSVs ---
stats_dir = os.path.join(OUT_DIR, "statistics")
os.makedirs(stats_dir, exist_ok=True)

per_subject_rows = []

for i, subj in enumerate(subj_htd):
    per_subject_rows.append({
        "subject": subj,
        "lr_htd_acc": float(lr_htd_accs[i]),
        "lr_weng_acc": float(lr_weng_accs[i]),
        "mlp_htd_acc": float(mlp_htd_accs[i]),
        "mlp_weng_acc": float(mlp_weng_accs[i]),
        "glow_htd_100_acc": float(glow_htd_100[i]),
        "glow_htd_90_acc": float(glow_htd_90[i]),
        "glow_weng_100_acc": float(glow_weng_100[i]),
        "glow_weng_90_acc": float(glow_weng_90[i]),
    })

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

write_csv(os.path.join(stats_dir, "0_per_subject_results.csv"), per_subject_rows)
write_csv(os.path.join(stats_dir, "1_friedman_overview.csv"), friedman_overview)
write_csv(os.path.join(stats_dir, "2_condition_summary.csv"), summary_rows)
write_csv(os.path.join(stats_dir, "3_holm_posthoc.csv"), holm_rows)
write_csv(os.path.join(stats_dir, "4_operating_points.csv"), op_rows)
write_csv(os.path.join(stats_dir, "5_htd_vs_weng_robustness.csv"), feat_rows)
write_csv(os.path.join(stats_dir, "6_method_comparison_at_fixed_rejection.csv"), method_comparison_rows)

print(f"\nAll statistics saved to: {stats_dir}/")
print(f"All plots saved to:      {OUT_DIR}/")
