"""
Hyser 1-DOF regression baselines.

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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from libemg.datasets import get_dataset_list
from libemg.feature_extractor import FeatureExtractor


DATASET_DIR = os.environ.get("HYSER_DATASET_DIR", "/path/to/hyser_1dof")
RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "/path/to/results_clean")
OUT_ROOT = os.path.join(RESULTS_ROOT, "hyser_baselines")

ANALYSIS = "baseline"
SUBJECTS = list(range(20))
WIN_MS = 200
HOP_MS = 50

FEATURE_MODE = os.environ.get("FEATURE_MODE", "HTD").upper()
HTD_LIST = ["MAV", "SSC", "ZC", "WL"]
WENG_LIST = ["WENG"]

SEED = 0
NUM_EPOCHS = 10000
BATCH_SIZE = 1000
LR_RATE = 1e-3
DROPOUT = 0.2

os.makedirs(OUT_ROOT, exist_ok=True)
fe = FeatureExtractor()


def set_seed(seed=0):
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


def as_2d_float(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    return y


def extract_features_raw(feature_list, windows, feature_dic):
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


def extract_features_normalized(feature_list, windows, feature_dic, normalizer=None):
    feats, scaler = fe.extract_features(
        feature_list,
        windows,
        feature_dic=feature_dic,
        normalize=True,
        normalizer=normalizer,
        fix_feature_errors=True,
    )
    return np.asarray(feats, dtype=np.float32), scaler


def parse_windows_with_labels(odh, win, hop):
    return odh.parse_windows(win, hop, metadata_operations={"labels": "last_sample"})


def run_subject_lr(subj_idx, dataset, win, hop, feature_list, feature_dic, out_root):
    data = dataset.prepare_data(subjects=[subj_idx], split=True)

    train_windows, train_meta = parse_windows_with_labels(data["Train"], win, hop)
    test_windows, test_meta = parse_windows_with_labels(data["Test"], win, hop)

    X_train = extract_features_raw(feature_list, train_windows, feature_dic)
    X_test = extract_features_raw(feature_list, test_windows, feature_dic)
    y_train = as_2d_float(train_meta["labels"])
    y_test = as_2d_float(test_meta["labels"])

    model = LinearRegression(n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test).astype(np.float32)

    mae = float(mean_absolute_error(y_test, pred))
    mae_per_output = np.mean(np.abs(y_test - pred), axis=0).astype(np.float64)

    sub_dir = os.path.join(out_root, f"subject{subj_idx + 1:02d}")
    os.makedirs(sub_dir, exist_ok=True)
    np.save(os.path.join(sub_dir, "pred_test.npy"), pred)
    np.save(os.path.join(sub_dir, "y_test.npy"), y_test)

    metrics = {
        "dataset": "Hyser1DOF",
        "subject": int(subj_idx + 1),
        "model": "LR",
        "analysis": ANALYSIS,
        "feature_mode": FEATURE_MODE,
        "test_mae": mae,
        "test_mae_per_output": [float(x) for x in mae_per_output],
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return mae, mae_per_output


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
    loss_fn = nn.L1Loss()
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
            improved = any(losses[-(i + 1)] - losses[-1] > 0.01 for i in range(1, 6))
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


def run_subject_mlp(subj_idx, dataset, win, hop, feature_list, feature_dic, out_root, device):
    set_seed(SEED)
    data = dataset.prepare_data(subjects=[subj_idx], split=True)

    train_windows, train_meta = parse_windows_with_labels(data["Train"], win, hop)
    X_train, scaler = extract_features_normalized(
        feature_list, train_windows, feature_dic, normalizer=None
    )
    y_train = as_2d_float(train_meta["labels"])

    test_windows, test_meta = parse_windows_with_labels(data["Test"], win, hop)
    X_test, _ = extract_features_normalized(
        feature_list, test_windows, feature_dic, normalizer=scaler
    )
    y_test = as_2d_float(test_meta["labels"])

    model = MLPR(dropout=DROPOUT)
    model.setup(n_outputs=y_train.shape[1], n_features=X_train.shape[1])
    model.to(device)
    last_loss = train_mlp(model, X_train, y_train, device)

    pred = predict_mlp(model, X_test, device)
    mae = float(mean_absolute_error(y_test, pred))
    mae_per_output = np.mean(np.abs(y_test - pred), axis=0).astype(np.float64)

    sub_dir = os.path.join(out_root, f"subject{subj_idx + 1:02d}")
    os.makedirs(sub_dir, exist_ok=True)
    np.save(os.path.join(sub_dir, "pred_test.npy"), pred)
    np.save(os.path.join(sub_dir, "y_test.npy"), y_test)

    metrics = {
        "dataset": "Hyser1DOF",
        "subject": int(subj_idx + 1),
        "model": "MLP",
        "analysis": ANALYSIS,
        "feature_mode": FEATURE_MODE,
        "last_train_loss": float(last_loss),
        "test_mae": mae,
        "test_mae_per_output": [float(x) for x in mae_per_output],
    }
    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return mae, mae_per_output


def get_feature_config(fs):
    if FEATURE_MODE == "HTD":
        return HTD_LIST, {}
    if FEATURE_MODE == "WENG":
        return WENG_LIST, {"WENG_fs": fs}
    raise ValueError("FEATURE_MODE must be 'HTD' or 'WENG'")


def write_summary(model_name, feature_list, feature_dic, fs, maes, maes_per_output):
    maes = np.asarray(maes, dtype=np.float64)
    per_output = np.asarray(maes_per_output, dtype=np.float64)

    summary = {
        "dataset": "Hyser1DOF",
        "model": model_name,
        "analysis": ANALYSIS,
        "subjects": SUBJECTS,
        "fs": int(fs),
        "window_ms": WIN_MS,
        "hop_ms": HOP_MS,
        "feature_mode": FEATURE_MODE,
        "feature_list": feature_list,
        "feature_dic": feature_dic,
        "n_subjects": len(SUBJECTS),
        "mean_test_mae_all5": float(maes.mean()),
        "std_test_mae_all5": float(maes.std()),
        "per_subject_mae": [float(x) for x in maes],
        "mean_test_mae_per_finger": [float(x) for x in per_output.mean(axis=0)],
        "std_test_mae_per_finger": [float(x) for x in per_output.std(axis=0)],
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

    dataset = get_dataset_list("REGRESSION")["Hyser1DOF"](
        dataset_folder=DATASET_DIR,
        analysis=ANALYSIS,
    )
    fs = int(dataset.sampling)
    win = int(round(fs * WIN_MS / 1000))
    hop = int(round(fs * HOP_MS / 1000))
    feature_list, feature_dic = get_feature_config(fs)

    runners = {
        "LR": lambda s, out_dir: run_subject_lr(s, dataset, win, hop, feature_list, feature_dic, out_dir),
        "MLP": lambda s, out_dir: run_subject_mlp(s, dataset, win, hop, feature_list, feature_dic, out_dir, device),
    }

    for model_name, runner in runners.items():
        out_dir = os.path.join(OUT_ROOT, f"{model_name}_{FEATURE_MODE}")
        os.makedirs(out_dir, exist_ok=True)

        maes, per_output = [], []
        print(f"Running {model_name} {FEATURE_MODE}")
        for subj_idx in SUBJECTS:
            mae, mae_outputs = runner(subj_idx, out_dir)
            maes.append(mae)
            per_output.append(mae_outputs)
            print(f"  subject {subj_idx + 1:02d}: MAE={mae:.5f}")

        summary_path, summary = write_summary(
            model_name, feature_list, feature_dic, fs, maes, per_output
        )
        print(
            f"{model_name} {FEATURE_MODE}: "
            f"{summary['mean_test_mae_all5']:.5f} ± {summary['std_test_mae_all5']:.5f}"
        )
        print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
