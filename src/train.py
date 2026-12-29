"""Train PC-MTN v2 with early stopping and SMOTE."""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import (precision_recall_fscore_support, roc_curve,
                              auc, confusion_matrix, accuracy_score)
import matplotlib.pyplot as plt

try:
    from src.model import (PCMTNv2, focal_loss, physics_penalty_loss,
                           HAZARDS, SENSOR_COLS, GEO_COLS)
except ImportError:
    from model import (PCMTNv2, focal_loss, physics_penalty_loss,
                       HAZARDS, SENSOR_COLS, GEO_COLS)

# paths & hyperparameters
SEQUENCES_DIR = "./data/sequences"
OUTPUT_DIR    = "./results"

EPOCHS        = 80
BATCH_SIZE    = 64
LR            = 2e-4
WEIGHT_DECAY  = 5e-4
LAMBDA_PHYS   = 0.15
GAMMA_FOCAL   = 2.0
PATIENCE      = 8

HIDDEN        = 64
LEVELS        = 4
ATTN_WINDOW   = 16
HEAD_DROPOUT  = 0.35

# minority hazards to oversample
SMOTE_HAZARDS = ["heat", "fire", "flood", "leak"]
SMOTE_RATIO   = 0.6

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HAZARD_NAMES = list(HAZARDS)

torch.manual_seed(SEED)
np.random.seed(SEED)


def smote_timeseries(X, geo, y, hazard_idx, target_ratio=0.6, rng=None):
    """Oversample positive sequences for one hazard via interpolation."""
    if rng is None:
        rng = np.random.default_rng(SEED)

    pos_mask = y[:, hazard_idx] == 1
    neg_count = int((~pos_mask).sum())
    pos_count = int(pos_mask.sum())

    target_pos = int(neg_count * target_ratio)
    n_synthetic = max(0, target_pos - pos_count)

    if n_synthetic == 0 or pos_count < 2:
        return X, geo, y

    X_pos   = X[pos_mask]
    geo_pos = geo[pos_mask]
    y_pos   = y[pos_mask]

    X_new, geo_new, y_new = [], [], []
    for _ in range(n_synthetic):
        i, j = rng.choice(pos_count, size=2, replace=False)
        alpha = float(rng.uniform(0.2, 0.8))

        x_syn   = alpha * X_pos[i] + (1 - alpha) * X_pos[j]
        # small jitter so samples aren't strictly collinear
        x_syn  += rng.normal(0, 0.02, x_syn.shape).astype(np.float32)

        geo_syn = alpha * geo_pos[i] + (1 - alpha) * geo_pos[j]
        y_syn = y_pos[i].copy() if alpha >= 0.5 else y_pos[j].copy()

        X_new.append(x_syn)
        geo_new.append(geo_syn)
        y_new.append(y_syn)

    X_aug   = np.concatenate([X,   np.array(X_new,   dtype=np.float32)], axis=0)
    geo_aug = np.concatenate([geo, np.array(geo_new, dtype=np.float32)], axis=0)
    y_aug   = np.concatenate([y,   np.array(y_new,   dtype=np.float32)], axis=0)

    return X_aug, geo_aug, y_aug


def load_split(name, seq_dir):
    d = Path(seq_dir)
    X   = np.load(d / f"X_{name}.npy")
    geo = np.load(d / f"geo_{name}.npy")
    y   = np.load(d / f"y_{name}.npy")
    if X.shape[1] != len(SENSOR_COLS):
        raise ValueError(
            f"X_{name}.npy has {X.shape[1]} channels, expected {len(SENSOR_COLS)}. "
            "Check SENSOR_COLS in src/model.py matches your dataset."
        )
    return X, geo, y


def to_tensor(*arrays):
    return [torch.tensor(a, dtype=torch.float32) for a in arrays]


def compute_scaler(X):
    mean = X.mean(axis=(0, 2))
    std  = np.clip(X.std(axis=(0, 2)), 1e-6, None)
    return mean, std


def apply_scaler(X, mean, std):
    return (X - mean[None, :, None]) / std[None, :, None]


def normalise_geo(geo_tr, geo_va, geo_te, geo_cols):
    cont = ["slope_deg", "elevation_m", "catchment_area_ha"]
    cidx = [list(geo_cols).index(c) for c in cont]
    m = geo_tr[:, cidx].mean(0)
    s = np.clip(geo_tr[:, cidx].std(0), 1e-6, None)
    geo_tr = geo_tr.copy(); geo_tr[:, cidx] = (geo_tr[:, cidx] - m) / s
    geo_va = geo_va.copy(); geo_va[:, cidx] = (geo_va[:, cidx] - m) / s
    geo_te = geo_te.copy(); geo_te[:, cidx] = (geo_te[:, cidx] - m) / s
    return geo_tr, geo_va, geo_te, m, s, cidx


def batches(X, X_raw, geo, y, batch_size, shuffle=True):
    n   = len(X)
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        b = idx[i:i+batch_size]
        yield X[b], X_raw[b], geo[b], y[b]


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best      = float("inf")
        self.best_state = None
        self.stopped_epoch = 0

    def step(self, val_loss, model, epoch):
        if val_loss < self.best - self.min_delta:
            self.best       = val_loss
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            self.counter    = 0
            self.stopped_epoch = epoch
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def train():
    print("=" * 65)
    print("PC-MTN v2 — Regularized Training Pipeline")
    print("=" * 65)
    print(f"Device       : {DEVICE}")
    print(f"Dropout      : {HEAD_DROPOUT}  (was 0.20)")
    print(f"Weight decay : {WEIGHT_DECAY}  (was 1e-4)")
    print(f"TCN levels   : {LEVELS}  (was 5)")
    print(f"Early stop   : patience={PATIENCE} epochs")
    print(f"SMOTE        : {SMOTE_HAZARDS}  ratio={SMOTE_RATIO}")

    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # load splits
    print("\nLoading sequences...")
    X_tr_raw, geo_tr_raw, y_tr = load_split("train", SEQUENCES_DIR)
    X_va_raw, geo_va_raw, y_va = load_split("val",   SEQUENCES_DIR)
    X_te_raw, geo_te_raw, y_te = load_split("test",  SEQUENCES_DIR)
    print(f"  Train {X_tr_raw.shape}  Val {X_va_raw.shape}  Test {X_te_raw.shape}")

    # smote on train split only
    print("\nApplying SMOTE to minority hazard classes (train only)...")
    rng = np.random.default_rng(SEED)
    for hz in SMOTE_HAZARDS:
        hz_idx = HAZARD_NAMES.index(hz)
        before = int(y_tr[:, hz_idx].sum())
        X_tr_raw, geo_tr_raw, y_tr = smote_timeseries(
            X_tr_raw, geo_tr_raw, y_tr, hz_idx, SMOTE_RATIO, rng)
        after = int(y_tr[:, hz_idx].sum())
        print(f"  {hz:<15} positives: {before:,} -> {after:,} "
              f"(+{after-before:,} synthetic)")

    # shuffle after smote
    idx = rng.permutation(len(X_tr_raw))
    X_tr_raw, geo_tr_raw, y_tr = X_tr_raw[idx], geo_tr_raw[idx], y_tr[idx]
    print(f"  Training set after SMOTE: {len(X_tr_raw):,} sequences")

    # normalize sensors
    print("\nNormalising sensor channels...")
    s_mean, s_std = compute_scaler(X_tr_raw)
    X_tr_norm = apply_scaler(X_tr_raw, s_mean, s_std)
    X_va_norm = apply_scaler(X_va_raw, s_mean, s_std)
    X_te_norm = apply_scaler(X_te_raw, s_mean, s_std)

    pd.DataFrame({"feature": SENSOR_COLS, "mean": s_mean, "std": s_std}
                 ).to_csv(out / "feature_scaler.csv", index=False)

    # normalize geo
    geo_tr_n, geo_va_n, geo_te_n, g_mean, g_std, cidx = normalise_geo(
        geo_tr_raw, geo_va_raw, geo_te_raw, GEO_COLS)

    pd.DataFrame({"feature": ["slope_deg","elevation_m","catchment_area_ha"],
                  "mean": g_mean, "std": g_std}
                 ).to_csv(out / "geo_scaler.csv", index=False)

    # move to device
    def dev(*arrs):
        return [torch.tensor(a, dtype=torch.float32).to(DEVICE) for a in arrs]

    X_tr_n, X_tr_r, G_tr, Y_tr = dev(X_tr_norm, X_tr_raw, geo_tr_n, y_tr)
    X_va_n, X_va_r, G_va, Y_va = dev(X_va_norm, X_va_raw, geo_va_n, y_va)
    X_te_n, X_te_r, G_te, Y_te = dev(X_te_norm, X_te_raw, geo_te_n, y_te)

    n_sensors = X_tr_n.shape[1]
    n_geo     = G_tr.shape[1]
    T         = X_tr_n.shape[2]

    # class weights
    wpath = Path(SEQUENCES_DIR) / "class_weights.csv"
    if wpath.exists() and len(SMOTE_HAZARDS) == 0:
        wdf = pd.read_csv(wpath)
        pos_weight = torch.tensor(wdf["weight"].values, dtype=torch.float32).to(DEVICE)
    else:
        pos = Y_tr.sum(0)
        neg = len(Y_tr) - pos
        pos_weight = (neg / pos.clamp(min=1)).to(DEVICE)

    print(f"\nClass weights after SMOTE:")
    for hz, w in zip(HAZARD_NAMES, pos_weight.cpu()):
        print(f"  {hz:<15} {w:.2f}")

    # build model
    model = PCMTNv2(
        n_sensors=n_sensors,
        n_geo=n_geo,
        hidden=HIDDEN,
        levels=LEVELS,
        kernel_size=3,
        attn_window=min(ATTN_WINDOW, T),
        head_dropout=HEAD_DROPOUT,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {n_params:,} parameters")
    print(f"TCN receptive field: {model.encoder.receptive_field} steps "
          f"= {model.encoder.receptive_field*10/60:.1f} hours")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=LR/20)

    stopper = EarlyStopping(patience=PATIENCE)

    # training loop
    history = {k: [] for k in
               ["epoch","train_loss","val_loss",
                "train_focal","train_phys","val_focal","val_phys"]}

    print(f"\nTraining up to {EPOCHS} epochs with early stopping "
          f"(patience={PATIENCE})...")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss, t_foc, t_phy = [], [], []
        for xn, xr, g, yb in batches(X_tr_n, X_tr_r, G_tr, Y_tr, BATCH_SIZE):
            optimizer.zero_grad()
            logits = model.forward_logits(xn, g)
            fl  = focal_loss(logits, yb, pos_weight, GAMMA_FOCAL)
            pp  = physics_penalty_loss(logits, xr, g, HAZARD_NAMES)
            loss = fl + LAMBDA_PHYS * pp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss.append(loss.item()); t_foc.append(fl.item()); t_phy.append(pp.item())

        model.eval()
        v_loss, v_foc, v_phy = [], [], []
        with torch.no_grad():
            for xn, xr, g, yb in batches(
                    X_va_n, X_va_r, G_va, Y_va, BATCH_SIZE, shuffle=False):
                logits = model.forward_logits(xn, g)
                fl  = focal_loss(logits, yb, pos_weight, GAMMA_FOCAL)
                pp  = physics_penalty_loss(logits, xr, g, HAZARD_NAMES)
                v_loss.append((fl + LAMBDA_PHYS * pp).item())
                v_foc.append(fl.item()); v_phy.append(pp.item())

        scheduler.step()

        tl = float(np.mean(t_loss)); vl = float(np.mean(v_loss))
        for k, v in zip(
            ["epoch","train_loss","val_loss",
             "train_focal","train_phys","val_focal","val_phys"],
            [epoch, tl, vl,
             np.mean(t_foc), np.mean(t_phy),
             np.mean(v_foc), np.mean(v_phy)]):
            history[k].append(float(v))

        stopped = stopper.step(vl, model, epoch)

        best_mark = " ← best" if stopper.counter == 0 else ""
        print(f"  Epoch {epoch:3d}/{EPOCHS}  "
              f"train={tl:.4f} (f={np.mean(t_foc):.4f} p={np.mean(t_phy):.4f})  "
              f"val={vl:.4f} (f={np.mean(v_foc):.4f} p={np.mean(v_phy):.4f})  "
              f"lr={scheduler.get_last_lr()[0]:.2e}{best_mark}")

        if stopped:
            print(f"\nEarly stopping at epoch {epoch}. "
                  f"Best val_loss={stopper.best:.4f} at epoch {stopper.stopped_epoch}.")
            break

    model.load_state_dict(stopper.best_state)
    best_epoch = stopper.stopped_epoch
    print(f"Restored best weights from epoch {best_epoch}.")

    ckpt = out / "pcmtn_v2_best.mdlus"
    model.save(str(ckpt))
    print(f"PhysicsNeMo checkpoint -> {ckpt}")

    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)

    # training plots
    hist = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist["epoch"], hist["train_loss"], marker="o", ms=3, label="Train Loss")
    ax.plot(hist["epoch"], hist["val_loss"],   marker="s", ms=3, label="Val Loss")
    ax.axvline(best_epoch, color="green", ls="--", lw=1.5,
               label=f"Best model (epoch {best_epoch})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Total Loss")
    ax.set_title("PC-MTN v2 Training Progress (with early stopping)")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out / "loss_curve.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist["epoch"], hist["train_focal"], label="Train Focal (label loss)")
    ax.plot(hist["epoch"], hist["train_phys"],  label="Train Physics Penalty")
    ax.plot(hist["epoch"], hist["val_focal"],   ls="--", label="Val Focal")
    ax.plot(hist["epoch"], hist["val_phys"],    ls="--", label="Val Physics")
    ax.axvline(best_epoch, color="green", ls="--", lw=1.5,
               label=f"Best model (epoch {best_epoch})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss component")
    ax.set_title("Focal Loss vs Physics Penalty")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out / "loss_components.png", dpi=150); plt.close()
    print("Saved loss_curve.png, loss_components.png")

    # test eval
    print("\nEvaluating on test set (pure model output, no physics override)...")
    model.eval()
    with torch.no_grad():
        risk_test, _ = model(X_te_n, G_te)

    y_true = Y_te.cpu().numpy()
    y_prob = risk_test.cpu().numpy()
    y_pred = (y_prob >= 0.5).astype(int)

    results = []
    for i, hz in enumerate(HAZARD_NAMES):
        yt, yp, ypr = y_true[:,i], y_pred[:,i], y_prob[:,i]
        prec, rec, f1, _ = precision_recall_fscore_support(
            yt, yp, average="binary", zero_division=0)
        acc = accuracy_score(yt, yp)
        try:    auc_s = auc(*roc_curve(yt, ypr)[:2])
        except: auc_s = float("nan")
        results.append(dict(hazard=hz, accuracy=round(acc,4),
                            precision=round(prec,4), recall=round(rec,4),
                            f1_score=round(f1,4), auc=round(auc_s,4),
                            n_positive=int(yt.sum()), n_total=len(yt)))

    res_df = pd.DataFrame(results)
    res_df.to_csv(out / "test_results.csv", index=False)
    print("\nTest results (pure model):")
    print(res_df.to_string(index=False))

    # eval plots
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(HAZARD_NAMES)); w = 0.2
    ax.bar(x-1.5*w, res_df["accuracy"],  w, label="Accuracy")
    ax.bar(x-0.5*w, res_df["precision"], w, label="Precision")
    ax.bar(x+0.5*w, res_df["recall"],    w, label="Recall")
    ax.bar(x+1.5*w, res_df["f1_score"],  w, label="F1 Score")
    ax.set_xticks(x); ax.set_xticklabels(HAZARD_NAMES, rotation=20)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("PC-MTN v2 Per-Hazard Test Performance (early stopping + SMOTE)")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(out / "metrics_bar.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 7))
    for i, hz in enumerate(HAZARD_NAMES):
        fpr, tpr, _ = roc_curve(y_true[:,i], y_prob[:,i])
        plt.plot(fpr, tpr, label=f"{hz} (AUC={auc(fpr,tpr):.3f})")
    plt.plot([0,1],[0,1],"k--",alpha=0.3,label="Random")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("ROC Curves — All Hazard Heads"); plt.legend(fontsize=9)
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out / "roc_curves.png", dpi=150); plt.close()

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, hz in enumerate(HAZARD_NAMES):
        cm = confusion_matrix(y_true[:,i], y_pred[:,i])
        axes[i].imshow(cm, cmap="Blues")
        axes[i].set_title(hz)
        axes[i].set_xticks([0,1]); axes[i].set_xticklabels(["No","Yes"])
        axes[i].set_yticks([0,1]); axes[i].set_yticklabels(["No","Yes"])
        axes[i].set_xlabel("Predicted"); axes[i].set_ylabel("Actual")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                axes[i].text(c,r,str(cm[r,c]),ha="center",va="center",
                            color="white" if cm[r,c]>cm.max()/2 else "black")
    if len(HAZARD_NAMES) < len(axes):
        axes[-1].axis("off")
    plt.suptitle(f"Confusion Matrices — Test Set (best model: epoch {best_epoch})")
    plt.tight_layout(); plt.savefig(out / "confusion_matrices.png", dpi=150); plt.close()
    print("Saved metrics_bar.png, roc_curves.png, confusion_matrices.png")

    # save summary
    summary = {
        "model_version":      "PCMTNv2-regularized",
        "checkpoint":         str(ckpt),
        "best_epoch":         best_epoch,
        "best_val_loss":      round(stopper.best, 4),
        "model_parameters":   n_params,
        "tcn_levels":         LEVELS,
        "tcn_hidden":         HIDDEN,
        "rf_steps":           model.encoder.receptive_field,
        "rf_hours":           round(model.encoder.receptive_field*10/60, 1),
        "head_dropout":       HEAD_DROPOUT,
        "weight_decay":       WEIGHT_DECAY,
        "smote_hazards":      SMOTE_HAZARDS,
        "smote_ratio":        SMOTE_RATIO,
        "early_stop_patience":PATIENCE,
        "train_samples":      len(X_tr_n),
        "val_samples":        len(X_va_n),
        "test_samples":       len(X_te_n),
        "mean_accuracy":      round(float(res_df["accuracy"].mean()),  4),
        "mean_precision":     round(float(res_df["precision"].mean()), 4),
        "mean_recall":        round(float(res_df["recall"].mean()),    4),
        "mean_f1":            round(float(res_df["f1_score"].mean()),  4),
        "mean_auc":           round(float(res_df["auc"].mean()),       4),
        "physics_role":       "training penalty only — no inference override",
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    for k, v in summary.items():
        print(f"  {k:<30} {v}")
    print(f"\nAll outputs -> {out}/")
    print("Done.")


if __name__ == "__main__":
    train()
