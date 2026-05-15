"""
ContinuousTransitions classification baselines.

Trains logistic regression and MLP baselines for each subject and saves the
predictions, targets, probabilities, per-subject metrics, and summary files used
by the analysis scripts.
"""

import os
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from libemg.datasets import get_dataset_list
from libemg.feature_extractor import FeatureExtractor


DATASET_DIR = os.environ.get("CT_DATASET_DIR", "/path/to/ContinuousTransitions")
RESULTS_ROOT = os.environ.get("RESULTS_ROOT", "/path/to/results_clean")
OUT_ROOT = os.path.join(RESULTS_ROOT, "ct_baselines")

N_SUBJECTS = 43
SUBJECTS = list(range(N_SUBJECTS))
FS = 2000
WIN_SAMPLES = 400
HOP_SAMPLES = 100
N_CLASSES = 7

FEATURE_MODE = os.environ.get("FEATURE_MODE", "HTD").upper()
HTD_LIST = ["MAV", "SSC", "ZC", "WL"]
WENG_LIST = ["WENG"]

SEED = 0
BATCH_SIZE = 1000
LR_RATE = 1e-3
DROPOUT = 0.2
NUM_EPOCHS = 10000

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


def build_Xy(odh, feature_list, feature_dic, normalizer=None):
    windows, meta = odh.parse_windows(WIN_SAMPLES, HOP_SAMPLES)
    y = np.asarray(meta["classes"], dtype=np.int64).ravel()
    X, scaler = extract_features_normalized(feature_list, windows, feature_dic, normalizer)
    return X, y, scaler


class MLPC(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.2, base_layers=(128, 64, 32)):
        super().__init__()
        layers = np.maximum((np.array(base_layers) * n_features) // 32, 1).astype(int)
        self.net = nn.Sequential(
            nn.Linear(n_features, int(layers[0])), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(int(layers[0]), int(layers[1])), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(int(layers[1]), int(layers[2])), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(int(layers[2]), n_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(model, X_train, y_train, device):
    dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=LR_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9)
    loss_fn = nn.CrossEntropyLoss()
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
            improved = any(losses[-i] - losses[-1] > 0.01 for i in range(2, 6))
            if not improved:
                break

    model.eval()
    return losses[-1]


@torch.no_grad()
def predict_mlp(model, X, device):
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    logits = []
    for i in range(0, len(X_t), 4096):
        logits.append(model(X_t[i:i + 4096]).cpu().numpy())

    logits = np.vstack(logits)
    pred = logits.argmax(axis=1).astype(np.int32)
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = (exp_logits / exp_logits.sum(axis=1, keepdims=True)).astype(np.float32)
    return pred, proba


def per_class_accuracy(y_true, pred):
    return {
        int(c): float(accuracy_score(y_true[y_true == c], pred[y_true == c]))
        for c in range(N_CLASSES)
        if (y_true == c).sum() > 0
    }


def save_classification_outputs(out_dir, subj_idx, model_name, pred, y_test, proba, acc, extra=None):
    sub_dir = os.path.join(out_dir, f"subject{subj_idx + 1:02d}")
    os.makedirs(sub_dir, exist_ok=True)

    np.save(os.path.join(sub_dir, "pred_test.npy"), pred.astype(np.int32))
    np.save(os.path.join(sub_dir, "y_test.npy"), y_test.astype(np.int32))
    np.save(os.path.join(sub_dir, "proba_test.npy"), proba.astype(np.float32))

    metrics = {
        "dataset": "ContinuousTransitions",
        "subject": int(subj_idx + 1),
        "model": model_name,
        "feature_mode": FEATURE_MODE,
        "normalize_features": True,
        "test_accuracy": float(acc),
        "per_class_acc": per_class_accuracy(y_test, pred),
    }
    if extra:
        metrics.update(extra)

    with open(os.path.join(sub_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


def run_subject_lr(subj_idx, dataset, feature_list, feature_dic, out_dir):
    set_seed(SEED)
    data = dataset.prepare_data(split=True, subjects=[subj_idx])

    X_train, y_train, scaler = build_Xy(data["Train"], feature_list, feature_dic, normalizer=None)

    test_windows, test_meta = data["Test"].parse_windows(WIN_SAMPLES, HOP_SAMPLES)
    X_test, _ = extract_features_normalized(feature_list, test_windows, feature_dic, normalizer=scaler)
    y_test = np.asarray(test_meta["classes"], dtype=np.int64).ravel()

    model = LogisticRegression(
        max_iter=5000,
        C=1.0,
        solver="lbfgs",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test).astype(np.int32)
    proba = model.predict_proba(X_test).astype(np.float32)
    acc = float(accuracy_score(y_test, pred))

    save_classification_outputs(out_dir, subj_idx, "LR", pred, y_test, proba, acc)
    return acc


def run_subject_mlp(subj_idx, dataset, feature_list, feature_dic, out_dir, device):
    set_seed(SEED)
    data = dataset.prepare_data(split=True, subjects=[subj_idx])

    X_train, y_train, scaler = build_Xy(data["Train"], feature_list, feature_dic, normalizer=None)

    test_windows, test_meta = data["Test"].parse_windows(WIN_SAMPLES, HOP_SAMPLES)
    X_test, _ = extract_features_normalized(feature_list, test_windows, feature_dic, normalizer=scaler)
    y_test = np.asarray(test_meta["classes"], dtype=np.int64).ravel()

    model = MLPC(
        n_features=X_train.shape[1],
        n_classes=N_CLASSES,
        dropout=DROPOUT,
    ).to(device)

    last_loss = train_mlp(model, X_train, y_train, device)
    pred, proba = predict_mlp(model, X_test, device)
    acc = float(accuracy_score(y_test, pred))

    save_classification_outputs(
        out_dir,
        subj_idx,
        "MLP",
        pred,
        y_test,
        proba,
        acc,
        extra={"last_train_loss": float(last_loss)},
    )
    return acc


def get_feature_config():
    if FEATURE_MODE == "HTD":
        return HTD_LIST, {}
    if FEATURE_MODE == "WENG":
        return WENG_LIST, {"WENG_fs": FS}
    raise ValueError("FEATURE_MODE must be 'HTD' or 'WENG'")


def write_summary(model_name, accs):
    accs = np.asarray(accs, dtype=np.float64)
    summary = {
        "dataset": "ContinuousTransitions",
        "model": model_name,
        "feature_mode": FEATURE_MODE,
        "normalize_features": True,
        "n_subjects": N_SUBJECTS,
        "mean_accuracy": float(accs.mean()),
        "std_accuracy": float(accs.std()),
        "min_accuracy": float(accs.min()),
        "max_accuracy": float(accs.max()),
        "per_subject_acc": [float(x) for x in accs],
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

    dataset = get_dataset_list("CLASSIFICATION")["ContinuousTransitions"](
        dataset_folder=DATASET_DIR
    )
    feature_list, feature_dic = get_feature_config()

    runners = {
        "LR": lambda s, out_dir: run_subject_lr(s, dataset, feature_list, feature_dic, out_dir),
        "MLP": lambda s, out_dir: run_subject_mlp(s, dataset, feature_list, feature_dic, out_dir, device),
    }

    for model_name, runner in runners.items():
        out_dir = os.path.join(OUT_ROOT, f"{model_name}_{FEATURE_MODE}")
        os.makedirs(out_dir, exist_ok=True)

        accs = []
        print(f"Running {model_name} {FEATURE_MODE}")
        for subj_idx in SUBJECTS:
            acc = runner(subj_idx, out_dir)
            accs.append(acc)
            print(f"  subject {subj_idx + 1:02d}: acc={acc * 100:.1f}%")

        summary_path, summary = write_summary(model_name, accs)
        print(
            f"{model_name} {FEATURE_MODE}: "
            f"{summary['mean_accuracy'] * 100:.2f}% ± {summary['std_accuracy'] * 100:.2f}%"
        )
        print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
