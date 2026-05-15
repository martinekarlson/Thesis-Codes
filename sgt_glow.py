"""
SGT multi-DOF Glow regression training script.

Trains a conditional Glow flow per subject, modeling p(y|x) where y is
the 2-DOF target (hand open/close, pronation/supination) and x is the
EMG feature vector. Saves predictions, NLLs, and per-subject metrics
for downstream analysis.

Data is loaded manually because labels and EMG live in separate files
at different rates; labels are upsampled to EMG rate by linear
interpolation before windowing.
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
from scipy.interpolate import interp1d

from libemg.feature_extractor import FeatureExtractor


# --- Config ---
DATASET_DIR = "/path/to/sgt"              # folder containing subject-001/, subject-002/, ...
_BASE_OUT   = "/path/to/results/sgt_glow"

N_SUBJECTS   = 16
FS           = 200
WIN_MS       = 200
HOP_MS       = 50
WIN_SAMPLES  = int(FS * WIN_MS / 1000)
HOP_SAMPLES  = int(FS * HOP_MS / 1000)

N_REPS_TRAIN = 6
N_REPS_TEST  = 3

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


# --- Data loading (manual, with label upsampling) ---
def load_subject_data(subj_idx, cycle_title, n_reps):
    """
    Load raw EMG and aligned labels for one subject.
    EMG is at FS Hz; labels are stored at lower rate and upsampled per rep.
    Returns (emg_all, labels_all) concatenated across reps.
    """
    subj_str  = str(subj_idx).zfill(3)
    base_path = os.path.join(DATASET_DIR, f"subject-{subj_str}", cycle_title)
    cycles    = ['0'] if cycle_title == "within-sgt" else ['0', '1']

    emg_all, labels_all = [], []

    for cycle in cycles:
        label_path  = os.path.join(base_path, f"C_{cycle}.txt")
        labels_full = np.loadtxt(label_path, delimiter=",", dtype=np.float32)

        n_label_rows  = labels_full.shape[0]
        labels_per_rep = n_label_rows // n_reps
        assert labels_per_rep * n_reps == n_label_rows, \
            f"Label rows {n_label_rows} not evenly divisible by {n_reps}"

        for rep in range(n_reps):
            emg_path = os.path.join(base_path, f"C_{cycle}_R_{rep}_emg.csv")
            emg = np.loadtxt(emg_path, delimiter=",", dtype=np.float32)

            lab_chunk = labels_full[rep * labels_per_rep:(rep + 1) * labels_per_rep]

            # Upsample labels to EMG rate by linear interpolation
            n_emg    = emg.shape[0]
            n_labels = lab_chunk.shape[0]
            x_src    = np.linspace(0, 1, n_labels)
            x_dst    = np.linspace(0, 1, n_emg)
            interp   = interp1d(x_src, lab_chunk, axis=0, kind='linear')
            lab_up   = interp(x_dst).astype(np.float32)

            emg_all.append(emg)
            labels_all.append(lab_up)

    return (np.concatenate(emg_all, axis=0),
            np.concatenate(labels_all, axis=0))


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


def build_Xy(subj_idx, cycle_title, n_reps, feature_list, feature_dic):
    """Load EMG + upsampled labels, window manually, extract features."""
    emg, labels = load_subject_data(subj_idx, cycle_title, n_reps)

    n_samples = emg.shape[0]
    X_list, y_list = [], []
    start = 0
    while start + WIN_SAMPLES <= n_samples:
        X_list.append(emg[start:start + WIN_SAMPLES])
        y_list.append(labels[start + WIN_SAMPLES - 1])
        start += HOP_SAMPLES

    # shape: (N, channels, samples)
    windows = np.stack(X_list, axis=0).transpose(0, 2, 1)
    y       = ensure_2d_float32(np.stack(y_list, axis=0))
    X       = extract_features(feature_list, windows, feature_dic)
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

    def get_hidden_activation(self, y, x):
        """
        Return the hidden activation just before the final linear layer
        in self.net. Used for plot 8 / 10 in the analysis script
        (PCA / t-SNE of the last block's latent representation).
        """
        y1 = y[:, :self.split]
        h  = torch.cat([y1, x], dim=1)
        # self.net = [Linear, ReLU, Linear, ReLU, Linear]
        h = self.net[0](h)   # Linear
        h = self.net[1](h)   # ReLU
        h = self.net[2](h)   # Linear
        h = self.net[3](h)   # ReLU  <- hidden activation
        return h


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

    @torch.no_grad()
    def extract_activations(self, y, x):
        """
        Run forward through all blocks except the last, then return the
        last block's coupling hidden activation. Used for the analysis
        plots that visualise the learned latent representation.
        """
        logdet = torch.zeros(y.size(0), device=y.device)
        for block in self.blocks[:-1]:
            y, logdet = block(y, x, logdet, reverse=False)
        return self.blocks[-1].coupling.get_hidden_activation(y, x)


# --- Training loop ---
def train_no_val(flow, train_loader):
    """Plateau-based early stopping. Uses StepLR scheduler. Returns (best_loss, last_epoch)."""
    opt   = optim.Adam(flow.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.9)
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

        sched.step()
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
def run_subject(subj_idx, feature_list, feature_dic):
    print(f"\n=== Subject {subj_idx+1:02d} ===")
    set_seed(SEED)

    Xtr, ytr = build_Xy(subj_idx + 1, "within-sgt",
                        N_REPS_TRAIN, feature_list, feature_dic)
    Xte, yte = build_Xy(subj_idx + 1, "combined-sgt",
                        N_REPS_TEST,  feature_list, feature_dic)

    print(f"  Train: {Xtr.shape}, y: {ytr.shape}")
    print(f"  Test:  {Xte.shape}, y: {yte.shape}")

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

        z_test, _ = flow.forward(Yt, Xt)
        z_test    = z_test.cpu().numpy().astype(np.float32)
        act_test  = flow.extract_activations(Yt, Xt).cpu().numpy().astype(np.float32)

    yhat = (yhat_s * y_sd) + y_mu

    mae         = float(mean_absolute_error(yte, yhat))
    mae_per_dof = np.mean(np.abs(yte - yhat), axis=0).astype(np.float64)

    print(f"  Test MAE:         {mae:.6f}")
    print(f"  Test MAE per DOF: {mae_per_dof}")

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
    np.save(os.path.join(sub_dir, "z_test.npy"),        z_test)
    np.save(os.path.join(sub_dir, "x_test_std.npy"),  Xte_s.astype(np.float32))
    np.save(os.path.join(sub_dir, "act_test.npy"),    act_test)

    metrics = {
        "dataset":          "SGT_multiDOF",
        "subject":          int(subj_idx + 1),
        "window_ms":        WIN_MS,
        "hop_ms":           HOP_MS,
        "feature_mode":     FEATURE_MODE,
        "feature_list":     feature_list,
        "feature_dic":      feature_dic,
        "x_dim":            int(Xtr.shape[1]),
        "y_dim":            int(ytr.shape[1]),
        "K_steps":          int(K_STEPS),
        "hidden":           int(HIDDEN),
        "s_scale":          float(S_SCALE),
        "alpha_mse":        float(ALPHA_MSE),
        "use_mc_mean":      bool(USE_MC_MEAN),
        "mc_samples":       int(N_SAMPLES) if USE_MC_MEAN else 0,
        "best_train_obj":   float(best_train_loss),
        "stopped_epoch":    int(last_epoch),
        "nll_test":         "true-target NLL in standardized target space",
        "nll_pred_test":    "prediction NLL in standardized target space",
        "test_mae":         float(mae),
        "test_mae_per_dof": [float(x) for x in mae_per_dof],
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return mae, mae_per_dof


# --- Main ---
if __name__ == "__main__":
    if FEATURE_MODE.upper() == "HTD":
        feature_list = HTD_LIST
        feature_dic  = {}
    elif FEATURE_MODE.upper() == "WENG":
        feature_list = WENG_LIST
        feature_dic  = {"WENG_fs": FS}
    else:
        raise ValueError("FEATURE_MODE must be 'HTD' or 'WENG'")

    maes        = []
    maes_per_dof = []

    for s in range(N_SUBJECTS):
        mae, mae_pd = run_subject(s, feature_list, feature_dic)
        maes.append(mae)
        maes_per_dof.append(mae_pd)

    maes = np.asarray(maes, dtype=np.float64)
    summary = {
        "dataset":         "SGT_multiDOF",
        "feature_mode":    FEATURE_MODE,
        "feature_list":    feature_list,
        "feature_dic":     feature_dic,
        "n_subjects":      N_SUBJECTS,
        "use_mc_mean":     bool(USE_MC_MEAN),
        "mc_samples":      int(N_SAMPLES) if USE_MC_MEAN else 0,
        "mean_test_mae":   float(maes.mean()),
        "std_test_mae":    float(maes.std()),
        "per_subject_mae": maes.tolist(),
    }

    if len(maes_per_dof) > 0:
        pf = np.asarray(maes_per_dof, dtype=np.float64)
        summary["mean_test_mae_per_dof"] = [float(x) for x in pf.mean(axis=0)]
        summary["std_test_mae_per_dof"]  = [float(x) for x in pf.std(axis=0)]

    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL SUMMARY ===")
    print(f"Mean MAE: {summary['mean_test_mae']:.5f} ± {summary['std_test_mae']:.5f}")
    print(f"Saved to: {out_path}")