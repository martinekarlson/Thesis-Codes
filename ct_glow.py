"""
ContinuousTransitions Glow classification training script.

Trains a conditional Glow flow per subject, modeling p(x|c) where x is
the EMG feature vector and c is the one-hot class label. At inference,
predicts class = argmin_c NLL(x|c) and uses the NLL margin between the
two lowest-NLL classes as the confidence score for selective prediction.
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
from sklearn.metrics import accuracy_score

from libemg.datasets import get_dataset_list
from libemg.feature_extractor import FeatureExtractor


# --- Config ---
DATASET_DIR = "/path/to/ContinuousTransitions"  # folder containing P02.hdf5, P03.hdf5, ...
_BASE_OUT   = "/path/to/results/ct_glow"

N_SUBJECTS  = 43
SUBJECTS    = list(range(N_SUBJECTS))
FS          = 2000
WIN_SAMPLES = 400   # 200 ms @ 2000 Hz
HOP_SAMPLES = 100   # 50 ms @ 2000 Hz
N_CLASSES   = 7
CLASS_NAMES = {
    0: "No Motion",       1: "Wrist Flexion",   2: "Wrist Extension",
    3: "Wrist Pronation", 4: "Wrist Supination",
    5: "Hand Close",      6: "Hand Open",
}

# Feature toggle:
FEATURE_MODE = "WENG"   # "HTD" or "WENG"
HTD_LIST  = ["MAV", "SSC", "ZC", "WL"]
WENG_LIST = ["WENG"]

OUT_DIR = os.path.join(_BASE_OUT, FEATURE_MODE.upper())
os.makedirs(OUT_DIR, exist_ok=True)

# Training
SEED         = 42
BATCH_SIZE   = 256
LR           = 1e-4
WEIGHT_DECAY = 0.0
MAX_EPOCHS   = 3000

# Plateau-based early stopping on training NLL
PLATEAU_START    = 50
PLATEAU_LOOKBACK = 5
PLATEAU_DELTA    = 1e-3
PLATEAU_PATIENCE = 5

# Glow architecture
K_STEPS = 3
HIDDEN  = 64
S_SCALE = 0.2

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


def build_Xy(odh, feature_list, feature_dic):
    """Window EMG and extract features + class labels."""
    windows, meta = odh.parse_windows(WIN_SAMPLES, HOP_SAMPLES)
    X = extract_features(feature_list, windows, feature_dic)
    y = np.asarray(meta["classes"], dtype=np.int64).ravel()
    return X, y


def standardize(X_train, X_other, eps=STD_EPS):
    """Standardize using train stats only. Clamp small stds to 1.0."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    Xtr = ((X_train - mu) / sd).astype(np.float32)
    Xot = ((X_other - mu) / sd).astype(np.float32)
    return Xtr, Xot, mu.astype(np.float32), sd.astype(np.float32)


def class_onehot(labels, n_classes=N_CLASSES):
    """Convert integer class labels to one-hot float numpy array."""
    N = labels.shape[0]
    oh = np.zeros((N, n_classes), dtype=np.float32)
    oh[np.arange(N), labels.astype(np.int64)] = 1.0
    return oh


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
    """Invertible 1x1 conv. Direct solve is fine for small dim."""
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
    """Conditional affine coupling: split x = [x1, x2]; (s,t) = NN([x1, c])."""
    def __init__(self, x_dim, c_dim, hidden=256, s_scale=0.2):
        super().__init__()
        self.split   = x_dim // 2
        self.s_scale = float(s_scale)
        in_dim  = self.split + c_dim
        out_dim = 2 * (x_dim - self.split)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
        # start near identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, c, logdet=None, reverse=False):
        x1, x2 = x[:, :self.split], x[:, self.split:]
        h = torch.cat([x1, c], dim=1)
        s, t = self.net(h).chunk(2, dim=1)
        s = self.s_scale * torch.tanh(s)
        if reverse:
            x2 = (x2 - t) * torch.exp(-s)
            x_out = torch.cat([x1, x2], dim=1)
            if logdet is not None:
                logdet = logdet - s.sum(dim=1)
            return x_out, logdet
        x2 = x2 * torch.exp(s) + t
        x_out = torch.cat([x1, x2], dim=1)
        if logdet is not None:
            logdet = logdet + s.sum(dim=1)
        return x_out, logdet


class GlowBlock(nn.Module):
    """One Glow block: ActNorm -> Inv1x1Conv -> AffineCoupling."""
    def __init__(self, x_dim, c_dim, hidden=256, s_scale=0.2):
        super().__init__()
        self.actnorm  = ActNorm(x_dim)
        self.conv1x1  = Invertible1x1Conv(x_dim)
        self.coupling = AffineCoupling(x_dim, c_dim, hidden=hidden, s_scale=s_scale)

    def forward(self, x, c, logdet=None, reverse=False):
        if not reverse:
            x, logdet = self.actnorm(x, logdet, reverse=False)
            x, logdet = self.conv1x1(x, logdet, reverse=False)
            x, logdet = self.coupling(x, c, logdet, reverse=False)
        else:
            x, logdet = self.coupling(x, c, logdet, reverse=True)
            x, logdet = self.conv1x1(x, logdet, reverse=True)
            x, logdet = self.actnorm(x, logdet, reverse=True)
        return x, logdet


class CondGlowClassifier(nn.Module):
    """K stacked GlowBlocks for p(x|c). Inference uses argmin NLL with margin."""
    def __init__(self, x_dim, c_dim=N_CLASSES, K=6, hidden=256, s_scale=0.2):
        super().__init__()
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.blocks = nn.ModuleList([
            GlowBlock(x_dim, c_dim, hidden=hidden, s_scale=s_scale)
            for _ in range(K)
        ])

    def forward(self, x, c):
        logdet = torch.zeros(x.size(0), device=x.device)
        for block in self.blocks:
            x, logdet = block(x, c, logdet, reverse=False)
        return x, logdet

    def nll(self, x, c):
        z, logdet = self.forward(x, c)
        const = 0.5 * self.x_dim * math.log(2 * math.pi)
        return 0.5 * (z ** 2).sum(dim=1) - logdet + const

    @torch.no_grad()
    def classify(self, x):
        """
        For each sample, compute NLL under all classes. Returns:
          pred_class  : argmin_c NLL
          winning_nll : NLL of the predicted class
          margin      : runner-up NLL minus winning NLL (confidence)
          all_nlls    : (N, n_classes) array of NLLs
        """
        N = x.size(0)
        all_nlls = torch.zeros(N, self.c_dim, device=x.device)
        for cls in range(self.c_dim):
            c = torch.zeros(N, self.c_dim, device=x.device)
            c[:, cls] = 1.0
            all_nlls[:, cls] = self.nll(x, c)

        sorted_nlls, _ = torch.sort(all_nlls, dim=1)
        pred_class  = all_nlls.argmin(dim=1)
        winning_nll = sorted_nlls[:, 0]
        margin      = sorted_nlls[:, 1] - sorted_nlls[:, 0]
        return (pred_class.cpu().numpy(),
                winning_nll.cpu().numpy(),
                margin.cpu().numpy(),
                all_nlls.cpu().numpy())


# --- Training loop ---
def train_flow(flow, train_loader):
    """Plateau-based early stopping on training NLL. Returns (best_loss, last_epoch)."""
    opt = optim.Adam(flow.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_loss   = float("inf")
    best_state  = None
    plateau_bad = 0
    epoch_losses = []

    for ep in range(1, MAX_EPOCHS + 1):
        flow.train()
        batch_losses = []

        for xb, cb in train_loader:
            xb, cb = xb.to(device), cb.to(device)
            loss = flow.nll(xb, cb).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            opt.step()
            batch_losses.append(loss.item())

        ep_loss = float(np.mean(batch_losses))
        epoch_losses.append(ep_loss)

        if ep == 1 or ep % 25 == 0:
            print(f"  Epoch {ep:04d} | train_nll {ep_loss:.4f}")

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
def run_subject(subj_idx, dataset, feature_list, feature_dic):
    print(f"\n=== Subject {subj_idx+1:02d}/{N_SUBJECTS} ===")
    set_seed(SEED)

    data = dataset.prepare_data(split=True, subjects=[subj_idx])
    X_train, y_train = build_Xy(data["Train"], feature_list, feature_dic)
    X_test,  y_test  = build_Xy(data["Test"],  feature_list, feature_dic)

    print(f"  Train: {X_train.shape}, classes: {np.unique(y_train)}")
    print(f"  Test:  {X_test.shape},  classes: {np.unique(y_test)}")

    X_train_s, X_test_s, x_mu, x_sd = standardize(X_train, X_test)
    c_train = class_onehot(y_train)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_s).float(),
                      torch.from_numpy(c_train).float()),
        batch_size=BATCH_SIZE, shuffle=True
    )

    x_dim = X_train_s.shape[1]
    flow  = CondGlowClassifier(
        x_dim=x_dim, c_dim=N_CLASSES,
        K=K_STEPS, hidden=HIDDEN, s_scale=S_SCALE
    ).to(device)

    best_loss, last_epoch = train_flow(flow, train_loader)
    print(f"  Best train_nll: {best_loss:.4f} | stopped @ epoch {last_epoch}")

    # Inference
    flow.eval()
    X_te = torch.from_numpy(X_test_s).float().to(device)
    pred_class, winning_nll, margin, all_nlls = flow.classify(X_te)

    acc = float(accuracy_score(y_test, pred_class))
    print(f"  Test accuracy: {acc*100:.2f}%")

    # Per-class accuracy
    per_class_acc = {}
    for c in range(N_CLASSES):
        mask = y_test == c
        if mask.sum() > 0:
            acc_c = float(accuracy_score(y_test[mask], pred_class[mask]))
            per_class_acc[int(c)] = acc_c
            print(f"    Class {c} ({CLASS_NAMES[c]}): {acc_c*100:.1f}%  (n={mask.sum()})")

    # Save artifacts
    sub_dir = os.path.join(OUT_DIR, f"subject{subj_idx+1:02d}")
    os.makedirs(sub_dir, exist_ok=True)

    torch.save(flow.state_dict(), os.path.join(sub_dir, "flow_state_dict.pt"))
    np.save(os.path.join(sub_dir, "x_mean.npy"),    x_mu)
    np.save(os.path.join(sub_dir, "x_std.npy"),     x_sd)
    np.save(os.path.join(sub_dir, "pred_test.npy"), pred_class.astype(np.int32))
    np.save(os.path.join(sub_dir, "y_test.npy"),    y_test.astype(np.int32))
    np.save(os.path.join(sub_dir, "nll_test.npy"),  winning_nll.astype(np.float32))
    np.save(os.path.join(sub_dir, "nll_margin.npy"), margin.astype(np.float32))
    np.save(os.path.join(sub_dir, "all_nlls.npy"),  all_nlls.astype(np.float32))

    metrics = {
        "dataset":        "ContinuousTransitions",
        "subject":        int(subj_idx + 1),
        "feature_mode":   FEATURE_MODE,
        "feature_list":   feature_list,
        "feature_dic":    feature_dic,
        "x_dim":          int(x_dim),
        "n_classes":      N_CLASSES,
        "K_steps":        int(K_STEPS),
        "hidden":         int(HIDDEN),
        "s_scale":        float(S_SCALE),
        "best_train_nll": float(best_loss),
        "stopped_epoch":  int(last_epoch),
        "test_accuracy":  acc,
        "per_class_acc":  per_class_acc,
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return acc


# --- Main ---
if __name__ == "__main__":
    ds_list = get_dataset_list("CLASSIFICATION")
    dataset = ds_list["ContinuousTransitions"](dataset_folder=DATASET_DIR)

    if FEATURE_MODE.upper() == "HTD":
        feature_list = HTD_LIST
        feature_dic  = {}
    elif FEATURE_MODE.upper() == "WENG":
        feature_list = WENG_LIST
        feature_dic  = {"WENG_fs": FS}
    else:
        raise ValueError("FEATURE_MODE must be 'HTD' or 'WENG'")

    accs = []
    for s in SUBJECTS:
        acc = run_subject(s, dataset, feature_list, feature_dic)
        accs.append(acc)

    accs = np.array(accs)
    summary = {
        "dataset":         "ContinuousTransitions",
        "feature_mode":    FEATURE_MODE,
        "feature_list":    feature_list,
        "subjects":        SUBJECTS,
        "n_subjects":      N_SUBJECTS,
        "mean_accuracy":   float(accs.mean()),
        "std_accuracy":    float(accs.std()),
        "min_accuracy":    float(accs.min()),
        "max_accuracy":    float(accs.max()),
        "per_subject_acc": [float(a) for a in accs],
    }

    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL SUMMARY ===")
    print(f"Mean accuracy: {accs.mean()*100:.2f}% ± {accs.std()*100:.2f}%")
    print(f"Saved to: {out_path}")