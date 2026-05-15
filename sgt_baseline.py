"""
SGT multi-DOF regression baselines.

Trains linear regression and MLP baselines for each subject and saves the
predictions, targets, per-subject metrics, and summary files used by the
analysis scripts.
"""

import os
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from libemg.feature_extractor import FeatureExtractor


DATASET_DIR = os.environ.get("SGT_DATASET_DIR", "/path/to/sgt")
RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "/path/to/results_clean")
OUT_ROOT = os.path.join(RESULTS_ROOT, "sgt_baselines")

N_SUBJECTS = 16
SUBJECTS = list(range(N_SUBJECTS))
FS = 200
WIN_SAMPLES = int(FS * 0.200)
HOP_SAMPLES = int(FS * 0.050)
N_REPS_TRAIN = 6
N_REPS_TEST = 3

FEATURE_MODE = os.environ.get("FEATURE_MODE", "WENG").upper()
HTD_LIST = ["MAV", "SSC", "ZC", "WL"]
WENG_LIST = ["WENG"]

SEED = 42
NUM_EPOCHS = 10000
BATCH_SIZE = 1000
LR_RATE = 1e-3
DROPOUT = 0.2

os.makedirs(OUT_ROOT, exist_ok=True)
fe = FeatureExtractor()


def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_subject_data(subj_idx, cycle_title, n_reps):
    subj_str = str(subj_idx).zfill(3)
    base_path = os.path.join(DATASET_DIR, f"subject-{subj_str}", cycle_title)
    cycles = ["0"] if cycle_title == "within-sgt" else ["0", "1"]

    emg_all, labels_all = [], []
    for cycle in cycles:
        label_path = os.path.join(base_path, f"C_{cycle}.txt")
        labels_full = np.loadtxt(label_path, delimiter=",", dtype=np.float32)
        labels_per_rep = labels_full.shape[0] // n_reps

        for rep in range(n_reps):
            emg_path = os.path.join(base_path, f"C_{cycle}_R_{rep}_emg.csv")
            emg = np.loadtxt(emg_path, delimiter=",", dtype=np.float32)
            labels = labels_full[rep * labels_per_rep:(rep + 1) * labels_per_rep]

            src = np.linspace(0, 1, labels.shape[0])
            dst = np.linspace(0, 1, emg.shape[0])
            labels_up = interp1d(src, labels, axis=0, kind="linear")(dst).astype(np.float32)

            emg_all.append(emg)
            labels_all.append(labels_up)

    return np.concatenate(emg_all, axis=0), np.concatenate(labels_all, axis=0)


def extract_features(feature_list, windows, feature_dic):
    out = fe.extract_features(
        feature_list,
        windows,
        feature_dic=feature_dic,
        fix_feature_errors=True,
    )
    if isinstance(out, np.ndarray):
        return np.asarray(out, dtype=np.float32)
    if isinstance(out, dict):
        parts = []
        for feature_name in feature_list:
            arr = np.asarray(out[feature_name])
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            parts.append(arr)
        return np.concatenate(parts, axis=1).astype(np.float32)
    raise TypeError(f"Unexpected feature output type: {type(out)}")


def build_Xy(subj_idx, cycle_title, n_reps, feature_list, feature_dic):
    emg, labels = load_subject_data(subj_idx, cycle_title, n_reps)
    X_list, y_list = [], []

    start = 0
    while start + WIN_SAMPLES <= emg.shape[0]:
        X_list.append(emg[start:start + WIN_SAMPLES])
        y_list.append(labels[start + WIN_SAMPLES - 1])
        start += HOP_SAMPLES

    windows = np.stack(X_list, axis=0).transpose(0, 2, 1)
    X = extract_features(feature_list, windows, feature_dic)
    y = np.stack(y_list, axis=0).astype(np.float32)
    return X, y


def run_subject_lr(subj_idx, feature_list, feature_dic, out_root):
    X_train, y_train = build_Xy(subj_idx + 1, "within-sgt", N_REPS_TRAIN, feature_list, feature_dic)
    X_test, y_test = build_Xy(subj_idx + 1, "combined-sgt", N_REPS_TEST, feature_list, feature_dic)

    model = LinearRegression(n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test).astype(np.float32)

    mae = float(mean_absolute_error(y_test, pred))
    mae_per_dof = np.mean(np.abs(y_test - pred), axis=0).astype(np.float64)

    sub_dir = os.path.join(out_root, f"subject{subj_idx + 1:02d}")
    os.makedirs(sub_dir, exist_ok=True)
    np.save(os.path.join(sub_dir, "pred_test.npy"), pred)
    np.save(os.path.join(sub_dir, "y_test.npy"), y_test)

    metrics = {
        "dataset": "SGT_multiDOF",
        "subject": int(subj_idx + 1),
        "model": "LR",
        "feature_mode": FEATURE_MODE,
        "test_mae": mae,
        "test_mae_per_dof": [float(x) for x in mae_per_dof],
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return mae, mae_per_dof


class MLPR(nn.Module):
    def __init__(self, base_layers=(128, 64, 32), dropout=0.2):
        super().__init__()
        self.base_layers = np.array(base_layers, dtype=int)
        self.dropout_p = dropout

    def setup(self, n_outputs, n_features):
        layers = np.maximum((self.base_layers * n_features) // 32, 1).astype(int)
        self.net = nn.Sequential(
            nn.Linear(n_features, int(layers[0])), nn.ReLU(), nn.Dropout(self.dropout_p),
            nn.Linear(int(layers[0]), int(layers[1])), nn.ReLU(), nn.Dropout(self.dropout_p),
            nn.Linear(int(layers[1]), int(layers[2])), nn.ReLU(), nn.Dropout(self.dropout_p),
            nn.Linear(int(layers[2]), n_outputs),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(model, X_train, y_train, device):
    dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float(),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=LR_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9)
    loss_fn = nn.MSELoss()
    losses = []

    for _ in range(NUM_EPOCHS):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        scheduler.step()
        losses.append(float(np.mean(batch_losses)))

        if len(losses) > 50:
            improved = any(
                losses[-(i + 1)] - losses[-1] > 0.001 * losses[0]
                for i in range(1, 6)
            )
            if not improved:
                break

    model.eval()
    return losses[-1]


@torch.no_grad()
def predict_mlp(model, X, device):
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    preds = []
    for i in range(0, len(X_t), 4096):
        preds.append(model(X_t[i:i + 4096]).cpu().numpy())
    return np.vstack(preds).astype(np.float32)


def run_subject_mlp(subj_idx, feature_list, feature_dic, out_root, device):
    set_seed(SEED)
    X_train, y_train = build_Xy(subj_idx + 1, "within-sgt", N_REPS_TRAIN, feature_list, feature_dic)
    X_test, y_test = build_Xy(subj_idx + 1, "combined-sgt", N_REPS_TEST, feature_list, feature_dic)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    model = MLPR(dropout=DROPOUT)
    model.setup(n_outputs=y_train.shape[1], n_features=X_train.shape[1])
    model.to(device)
    last_loss = train_mlp(model, X_train, y_train, device)

    pred = predict_mlp(model, X_test, device)
    mae = float(mean_absolute_error(y_test, pred))
    mae_per_dof = np.mean(np.abs(y_test - pred), axis=0).astype(np.float64)

    sub_dir = os.path.join(out_root, f"subject{subj_idx + 1:02d}")
    os.makedirs(sub_dir, exist_ok=True)
    np.save(os.path.join(sub_dir, "pred_test.npy"), pred)
    np.save(os.path.join(sub_dir, "y_test.npy"), y_test)

    metrics = {
        "dataset": "SGT_multiDOF",
        "subject": int(subj_idx + 1),
        "model": "MLP",
        "feature_mode": FEATURE_MODE,
        "last_train_loss": float(last_loss),
        "test_mae": mae,
        "test_mae_per_dof": [float(x) for x in mae_per_dof],
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return mae, mae_per_dof


def get_feature_config():
    if FEATURE_MODE == "HTD":
        return HTD_LIST, {}
    if FEATURE_MODE == "WENG":
        return WENG_LIST, {"WENG_fs": FS}
    raise ValueError("FEATURE_MODE must be 'HTD' or 'WENG'")


def write_summary(model_name, feature_list, feature_dic, maes, maes_per_dof):
    maes = np.asarray(maes, dtype=np.float64)
    per_dof = np.asarray(maes_per_dof, dtype=np.float64)

    summary = {
        "dataset": "SGT_multiDOF",
        "model": model_name,
        "feature_mode": FEATURE_MODE,
        "feature_list": feature_list,
        "feature_dic": feature_dic,
        "n_subjects": N_SUBJECTS,
        "mean_mae": float(maes.mean()),
        "std_mae": float(maes.std()),
        "per_subject_mae": [float(x) for x in maes],
        "mean_mae_per_dof": [float(x) for x in per_dof.mean(axis=0)],
        "std_mae_per_dof": [float(x) for x in per_dof.std(axis=0)],
        "per_subject_mae_per_dof": [[float(v) for v in row] for row in per_dof],
    }

    path = os.path.join(OUT_ROOT, f"summary_{model_name.lower()}_{FEATURE_MODE}.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    return path, summary


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")
    print(f"Feature mode: {FEATURE_MODE}")

    feature_list, feature_dic = get_feature_config()
    runners = {
        "LR": lambda s, out_dir: run_subject_lr(s, feature_list, feature_dic, out_dir),
        "MLP": lambda s, out_dir: run_subject_mlp(s, feature_list, feature_dic, out_dir, device),
    }

    for model_name, runner in runners.items():
        out_dir = os.path.join(OUT_ROOT, f"{model_name}_{FEATURE_MODE}")
        os.makedirs(out_dir, exist_ok=True)

        maes, per_dof = [], []
        print(f"Running {model_name} {FEATURE_MODE}")
        for subj_idx in SUBJECTS:
            mae, mae_dof = runner(subj_idx, out_dir)
            maes.append(mae)
            per_dof.append(mae_dof)
            print(f"  subject {subj_idx + 1:02d}: MAE={mae:.5f}")

        summary_path, summary = write_summary(model_name, feature_list, feature_dic, maes, per_dof)
        print(f"{model_name} {FEATURE_MODE}: {summary['mean_mae']:.5f} ± {summary['std_mae']:.5f}")
        print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
