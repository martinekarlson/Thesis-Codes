"""
Hyser 1-DOF Glow regression training script.

Trains a conditional Glow flow per subject, modeling p(y|x) where y is
the 5-finger force vector and x is the EMG feature vector. Saves
predictions, NLLs, and per-subject metrics for downstream analysis.
"""

import os
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error

from libemg.datasets import get_dataset_list
from libemg.feature_extractor import FeatureExtractor


# --- Config ---
DATASET_DIR = "/path/to/hyser_1dof"       # folder containing subject01_session1/, subject01_session2/, ...
_BASE_OUT   = "/path/to/results/hyser_glow"

ANALYSIS = "baseline"
SUBJECTS = list(range(20))
WIN_MS   = 200
HOP_MS   = 50

# Feature toggle: run script twice, once per feature mode.
FEATURE_MODE = "HTD"   # "HTD" or "WENG"
HTD_LIST  = ["MAV", "SSC", "ZC", "WL"]
WENG_LIST = ["WENG"]

OUT_DIR = os.path.join(_BASE_OUT, FEATURE_MODE.upper())
os.makedirs(OUT_DIR, exist_ok=True)

# Training
SEED         = 42
BATCH_SIZE   = 512
LR           = 1e-4
WEIGHT_DECAY = 0.0
MAX_EPOCHS   = 5000

# Plateau-based early stopping on training objective
PLATEAU_START    = 50
PLATEAU_LOOKBACK = 5
PLATEAU_DELTA    = 1e-3
PLATEAU_PATIENCE = 10

# Glow architecture
K_STEPS = 6
HIDDEN  = 256
S_SCALE = 0.2

# Loss: NLL + alpha * MSE on point prediction
ALPHA_MSE = 0.5

# Inference: Monte Carlo mean over N_SAMPLES samples from p(y|x)
USE_MC_MEAN = True
N_SAMPLES   = 20

# Standardization: clamp tiny std to 1.0 to avoid blow-up
STD_EPS = 1e-6


# --- Reproducibility / device ---
def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

fe = FeatureExtractor()


# --- Feature extraction + windowing ---
def extract_features(feature_list, windows, feature_dic):
    out = fe.extract_features(
        feature_list, windows,
        feature_dic=feature_dic,
        fix_feature_errors=True
    )
    if isinstance(out, np.ndarray):
        return np.asarray(out, dtype=np.float32)
    if isinstance(out, dict):
        parts = []
        for f in feature_list:
            a = np.asarray(out[f])
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            parts.append(a)
        return np.concatenate(parts, axis=1).astype(np.float32)
    raise TypeError(f"Unexpected extract_features return type: {type(out)}")


def build_Xy(odh, win, hop, feature_list, feature_dic):
    """Window EMG and aggregate labels to the last sample in each window."""
    windows, meta = odh.parse_windows(
        win, hop,
        metadata_operations={"labels": "last_sample"}
    )
    X = extract_features(feature_list, windows, feature_dic)
    y = ensure_2d_float32(meta["labels"])
    return X, y


def standardize_fit_apply(A_train, A_other, eps=STD_EPS):
    """Standardize using train statistics only."""
    mu = A_train.mean(axis=0, keepdims=True)
    sd = A_train.std(axis=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    A_train_s = (A_train - mu) / sd
    A_other_s = (A_other - mu) / sd
    return (A_train_s.astype(np.float32),
            A_other_s.astype(np.float32),
            mu.astype(np.float32),
            sd.astype(np.float32))


def ensure_2d_float32(a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    elif a.ndim > 2:
        a = a.reshape(a.shape[0], -1)
    return a


# --- Glow architecture ---
class ActNorm(nn.Module):
    """Per-dim affine normalization, initialized from the first batch."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, dim))
        self.logs = nn.Parameter(torch.zeros(1, dim))
        self.eps  = eps
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def initialize(self, y):
        mean = y.mean(dim=0, keepdim=True)
        std  = y.std(dim=0, keepdim=True) + self.eps
        self.bias.data.copy_(mean)
        self.logs.data.copy_(torch.log(std))
        self.initialized.fill_(True)

    def forward(self, y, logdet=None, reverse=False):
        if not self.initialized.item() and not reverse:
            self.initialize(y)
        ld = self.logs.sum()
        if reverse:
            y = y * torch.exp(self.logs) + self.bias
            if logdet is not None:
                logdet = logdet + ld
            return y, logdet
        y = (y - self.bias) * torch.exp(-self.logs)
        if logdet is not None:
            logdet = logdet - ld
        return y, logdet


class Invertible1x1Conv(nn.Module):
    """Invertible 1x1 conv. With small y_dim, direct solve is fine."""
    def __init__(self, dim):
        super().__init__()
        W = np.linalg.qr(np.random.randn(dim, dim))[0].astype(np.float32)
        self.W = nn.Parameter(torch.from_numpy(W))

    def forward(self, y, logdet=None, reverse=False):
        if reverse:
            y = torch.linalg.solve(self.W.float(), y.T).T
            if logdet is not None:
                logdet = logdet - torch.slogdet(self.W.float())[1]
            return y, logdet
        if logdet is not None:
            logdet = logdet + torch.slogdet(self.W.float())[1]
        y = y @ self.W.float().T
        return y, logdet


class AffineCoupling(nn.Module):
    """Conditional affine coupling: split y = [y1, y2]; (s,t) = NN([y1, x])."""
    def __init__(self, y_dim, x_dim, hidden=256, s_scale=0.2):
        super().__init__()
        self.split   = y_dim // 2
        self.s_scale = float(s_scale)
        in_dim  = self.split + x_dim
        out_dim = 2 * (y_dim - self.split)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
        # start near identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, y, x, logdet=None, reverse=False):
        y1, y2 = y[:, :self.split], y[:, self.split:]
        h = torch.cat([y1, x], dim=1)
        s, t = self.net(h).chunk(2, dim=1)
        s = self.s_scale * torch.tanh(s)
        if reverse:
            y2 = (y2 - t) * torch.exp(-s)
            y_out = torch.cat([y1, y2], dim=1)
            if logdet is not None:
                logdet = logdet - s.sum(dim=1)
            return y_out, logdet
        y2 = y2 * torch.exp(s) + t
        y_out = torch.cat([y1, y2], dim=1)
        if logdet is not None:
            logdet = logdet + s.sum(dim=1)
        return y_out, logdet


class GlowBlock(nn.Module):
    """One Glow block: ActNorm -> Inv1x1Conv -> AffineCoupling."""
    def __init__(self, y_dim, x_dim, hidden=256, s_scale=0.2):
        super().__init__()
        self.actnorm  = ActNorm(y_dim)
        self.conv1x1  = Invertible1x1Conv(y_dim)
        self.coupling = AffineCoupling(y_dim, x_dim, hidden=hidden, s_scale=s_scale)

    def forward(self, y, x, logdet=None, reverse=False):
        if not reverse:
            y, logdet = self.actnorm(y, logdet, reverse=False)
            y, logdet = self.conv1x1(y, logdet, reverse=False)
            y, logdet = self.coupling(y, x, logdet, reverse=False)
        else:
            y, logdet = self.coupling(y, x, logdet, reverse=True)
            y, logdet = self.conv1x1(y, logdet, reverse=True)
            y, logdet = self.actnorm(y, logdet, reverse=True)
        return y, logdet


class CondGlowFlow(nn.Module):
    """K stacked GlowBlocks for p(y|x)."""
    def __init__(self, x_dim, y_dim, K=6, hidden=256, s_scale=0.2):
        super().__init__()
        self.y_dim = y_dim
        self.blocks = nn.ModuleList([
            GlowBlock(y_dim, x_dim, hidden=hidden, s_scale=s_scale)
            for _ in range(K)
        ])

    def forward(self, y, x):
        logdet = torch.zeros(y.size(0), device=y.device)
        for block in self.blocks:
            y, logdet = block(y, x, logdet, reverse=False)
        return y, logdet

    def inverse(self, z, x):
        for block in reversed(self.blocks):
            z, _ = block(z, x, None, reverse=True)
        return z

    def nll(self, y, x):
        z, logdet = self.forward(y, x)
        const = 0.5 * self.y_dim * math.log(2 * math.pi)
        return 0.5 * (z ** 2).sum(dim=1) - logdet + const

    def predict_z0(self, x):
        # Gradient must flow through here for the MSE training loss.
        z = torch.zeros(x.size(0), self.y_dim, device=x.device)
        return self.inverse(z, x)

    @torch.no_grad()
    def predict_mc_mean(self, x, n_samples=20):
        ys = []
        for _ in range(n_samples):
            z = torch.randn(x.size(0), self.y_dim, device=x.device)
            ys.append(self.inverse(z, x))
        return torch.stack(ys, dim=0).mean(dim=0)


# --- Training loop ---
def train_no_val(flow, train_loader):
    """Plateau-based early stopping on training objective. Returns (best_loss, last_epoch)."""
    opt = optim.Adam(flow.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_loss   = float("inf")
    best_state  = None
    plateau_bad = 0
    epoch_losses = []

    for ep in range(1, MAX_EPOCHS + 1):
        flow.train()
        batch_losses = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            nll  = flow.nll(yb, xb).mean()
            yhat = flow.predict_z0(xb)
            mse  = torch.mean((yhat - yb) ** 2)
            loss = nll + ALPHA_MSE * mse

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            opt.step()
            batch_losses.append(loss.item())

        ep_loss = float(np.mean(batch_losses))
        epoch_losses.append(ep_loss)

        if ep == 1 or ep % 25 == 0:
            print(f"  Epoch {ep:04d} | train_obj {ep_loss:.6f}")

        if ep_loss < best_loss - 1e-8:
            best_loss   = ep_loss
            best_state  = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            plateau_bad = 0

        if ep >= PLATEAU_START and len(epoch_losses) >= PLATEAU_LOOKBACK + 1:
            recent_best = min(epoch_losses[-(PLATEAU_LOOKBACK + 1):-1])
            improved = (recent_best - epoch_losses[-1]) >= PLATEAU_DELTA
            if not improved:
                plateau_bad += 1
            else:
                plateau_bad = 0
            if plateau_bad >= PLATEAU_PATIENCE:
                print("  Early stopping (training plateau).")
                break

    if best_state is not None:
        flow.load_state_dict(best_state)
    return best_loss, ep


# --- Per-subject runner ---
def run_subject(subj_idx, dataset, WIN, HOP, feature_list, feature_dic):
    print(f"\n=== Subject {subj_idx+1:02d} ===")
    set_seed(SEED)

    out = dataset.prepare_data(subjects=[subj_idx], split=True)
    Xtr, ytr = build_Xy(out["Train"], WIN, HOP, feature_list, feature_dic)
    Xte, yte = build_Xy(out["Test"],  WIN, HOP, feature_list, feature_dic)

    Xtr_s, Xte_s, x_mu, x_sd = standardize_fit_apply(Xtr, Xte)
    ytr_s, yte_s, y_mu, y_sd = standardize_fit_apply(ytr, yte)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr_s).float(),
                      torch.from_numpy(ytr_s).float()),
        batch_size=BATCH_SIZE, shuffle=True
    )

    flow = CondGlowFlow(
        x_dim=Xtr_s.shape[1],
        y_dim=ytr_s.shape[1],
        K=K_STEPS, hidden=HIDDEN, s_scale=S_SCALE
    ).to(device)

    best_train_loss, last_epoch = train_no_val(flow, train_loader)
    print(f"  Best train_obj: {best_train_loss:.6f} | stopped @ epoch {last_epoch}")

    flow.eval()
    Xt = torch.from_numpy(Xte_s).float().to(device)
    Yt = torch.from_numpy(yte_s).float().to(device)

    with torch.no_grad():
        nll_true = flow.nll(Yt, Xt).cpu().numpy()
        if USE_MC_MEAN:
            yhat_s_t = flow.predict_mc_mean(Xt, n_samples=N_SAMPLES)
        else:
            yhat_s_t = flow.predict_z0(Xt)
        nll_pred = flow.nll(yhat_s_t, Xt).cpu().numpy()
        yhat_s = yhat_s_t.cpu().numpy()

    yhat = (yhat_s * y_sd) + y_mu

    mae_all5 = float(mean_absolute_error(yte, yhat))
    mae_pf   = np.mean(np.abs(yte - yhat), axis=0).astype(np.float64)

    print(f"  Test MAE (all 5 fingers): {mae_all5:.5f}")
    print(f"  Test MAE per finger:      {mae_pf}")

    # Save artifacts
    sub_dir = os.path.join(OUT_DIR, f"subject{subj_idx+1:02d}")
    os.makedirs(sub_dir, exist_ok=True)

    torch.save(flow.state_dict(), os.path.join(sub_dir, "flow_state_dict.pt"))
    np.save(os.path.join(sub_dir, "x_mean.npy"),   x_mu)
    np.save(os.path.join(sub_dir, "x_std.npy"),    x_sd)
    np.save(os.path.join(sub_dir, "y_mean.npy"),   y_mu)
    np.save(os.path.join(sub_dir, "y_std.npy"),    y_sd)
    np.save(os.path.join(sub_dir, "pred_test.npy"),     yhat.astype(np.float32))
    np.save(os.path.join(sub_dir, "y_test.npy"),        yte.astype(np.float32))
    np.save(os.path.join(sub_dir, "y_test_std.npy"),    yte_s.astype(np.float32))
    np.save(os.path.join(sub_dir, "nll_test.npy"),      nll_true.astype(np.float32))
    np.save(os.path.join(sub_dir, "nll_pred_test.npy"), nll_pred.astype(np.float32))

    metrics = {
        "dataset":             "Hyser1DOF",
        "subject":             int(subj_idx + 1),
        "analysis":            ANALYSIS,
        "window_ms":           WIN_MS,
        "hop_ms":              HOP_MS,
        "feature_mode":        FEATURE_MODE,
        "feature_list":        feature_list,
        "feature_dic":         feature_dic,
        "x_dim":               int(Xtr.shape[1]),
        "y_dim":               int(ytr.shape[1]),
        "K_steps":             int(K_STEPS),
        "hidden":              int(HIDDEN),
        "s_scale":             float(S_SCALE),
        "alpha_mse":           float(ALPHA_MSE),
        "use_mc_mean":         bool(USE_MC_MEAN),
        "mc_samples":          int(N_SAMPLES) if USE_MC_MEAN else 0,
        "best_train_obj":      float(best_train_loss),
        "stopped_epoch":       int(last_epoch),
        "nll_test":            "true-target NLL in standardized target space",
        "nll_pred_test":       "prediction NLL in standardized target space",
        "test_mae_all5":       float(mae_all5),
        "test_mae_per_finger": [float(x) for x in mae_pf],
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return mae_all5, mae_pf


# --- Main ---
if __name__ == "__main__":
    dataset = get_dataset_list("REGRESSION")["Hyser1DOF"](
        dataset_folder=DATASET_DIR, analysis=ANALYSIS
    )
    FS = int(dataset.sampling)

    WIN = int(round(FS * WIN_MS / 1000))
    HOP = int(round(FS * HOP_MS / 1000))

    if FEATURE_MODE.upper() == "HTD":
        feature_list = HTD_LIST
        feature_dic  = {}
    elif FEATURE_MODE.upper() == "WENG":
        feature_list = WENG_LIST
        feature_dic  = {"WENG_fs": FS}
    else:
        raise ValueError("FEATURE_MODE must be 'HTD' or 'WENG'")

    maes    = []
    maes_pf = []

    for s in SUBJECTS:
        mae_all5, mae_pf = run_subject(s, dataset, WIN, HOP, feature_list, feature_dic)
        maes.append(mae_all5)
        maes_pf.append(mae_pf)

    maes = np.asarray(maes, dtype=np.float64)
    summary = {
        "dataset":            "Hyser1DOF",
        "analysis":           ANALYSIS,
        "subjects":           SUBJECTS,
        "fs":                 FS,
        "window_ms":          WIN_MS,
        "hop_ms":             HOP_MS,
        "feature_mode":       FEATURE_MODE,
        "feature_list":       feature_list,
        "feature_dic":        feature_dic,
        "use_mc_mean":        bool(USE_MC_MEAN),
        "mc_samples":         int(N_SAMPLES) if USE_MC_MEAN else 0,
        "mean_test_mae_all5": float(maes.mean()) if len(maes) else None,
        "std_test_mae_all5":  float(maes.std())  if len(maes) else None,
    }

    if len(maes_pf) > 0:
        pf = np.asarray(maes_pf, dtype=np.float64)
        summary["mean_test_mae_per_finger"] = [float(x) for x in pf.mean(axis=0)]
        summary["std_test_mae_per_finger"]  = [float(x) for x in pf.std(axis=0)]

    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL SUMMARY ===")
    print(f"Mean MAE (all 5): {summary['mean_test_mae_all5']:.5f}")
    print(f"Std  MAE (all 5): {summary['std_test_mae_all5']:.5f}")
    print(f"Saved to: {out_path}")