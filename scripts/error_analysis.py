"""Test kümesinde hata analizi ve model karşılaştırma grafikleri.
Çıktılar:
- results/error_analysis.json
- results/error_samples.png (GRU'nun yanlış sınıflandırdığı test videolarından örnek kareler)
- results/model_comparison.png (iki modelin ROC + metrik karşılaştırması)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import CACHE, CLASSES, RESULTS
from evaluate import load_model, predict
from splits import load_splits, SPLIT_FILE


def main():
    sp = load_splits(SPLIT_FILE)
    test_items = sp["test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    preds = {}
    for name in ("baseline", "gru"):
        ckpt = RESULTS / name / "best.pt"
        model = load_model(name, ckpt, device)
        y, p = predict(model, test_items, CACHE, device)
        preds[name] = (y, p)

    y_true = preds["gru"][0]
    p_base = preds["baseline"][1]
    p_gru = preds["gru"][1]

    def collect_errors(probs):
        errs = []
        for idx, ((rel, y), pr) in enumerate(zip(test_items, probs)):
            pred = int(pr >= 0.5)
            if pred != int(y):
                meta_path = (CACHE / rel).with_suffix(".json")
                meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                errs.append({
                    "video": rel,
                    "true": CLASSES[int(y)],
                    "pred": CLASSES[pred],
                    "prob_violence": round(float(pr), 4),
                    "type": "FP" if pred == 1 else "FN",
                    "duration": round(float(meta["duration"]), 2) if meta.get("duration") else None,
                    "fps": round(float(meta["fps"]), 1) if meta.get("fps") else None,
                    "resolution": f"{meta.get('width')}x{meta.get('height')}" if meta.get("width") else None,
                })
        return errs

    base_errs = collect_errors(p_base)
    gru_errs = collect_errors(p_gru)
    base_set = {e["video"] for e in base_errs}
    gru_set = {e["video"] for e in gru_errs}

    summary = {
        "n_test": int(len(test_items)),
        "baseline_error_count": len(base_errs),
        "gru_error_count": len(gru_errs),
        "fixed_by_gru": sorted(base_set - gru_set),
        "regressed_by_gru": sorted(gru_set - base_set),
        "common_errors": sorted(base_set & gru_set),
        "baseline_errors": base_errs,
        "gru_errors": gru_errs,
    }
    out_json = RESULTS / "error_analysis.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1) Model karşılaştırma grafiği: sol ROC, sağ metrik çubukları
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax = axes[0]
    for name, color in (("baseline", "#5c7a89"), ("gru", "#e6a800")):
        y, p = preds[name]
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, color=color, lw=2.2, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_title("ROC Eğrisi Karşılaştırması")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[1]
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(keys))
    w = 0.35
    b_vals = [metrics["baseline"][k] for k in keys]
    g_vals = [metrics["gru"][k] for k in keys]
    r1 = ax.bar(x - w / 2, b_vals, w, label="baseline (MeanPool)", color="#5c7a89")
    r2 = ax.bar(x + w / 2, g_vals, w, label="gru (CNN-BiGRU)", color="#e6a800")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h*100:.1f}%",
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.90, 1.015)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Skor")
    ax.set_title("Test Kümesi Metrik Karşılaştırması (n=300)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=140)
    plt.close(fig)

    # 2) GRU yanlış sınıflandırılan örneklerden görsel şerit (her video için 4 kare)
    if gru_errs:
        n_rows = len(gru_errs)
        n_cols = 4
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(9.5, 2.2 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, 0)
        frame_idxs = [1, 5, 10, 14]
        for r, err in enumerate(gru_errs):
            arr = np.load(CACHE / err["video"])
            for c, fi in enumerate(frame_idxs):
                axes[r, c].imshow(arr[fi])
                axes[r, c].axis("off")
            tag = f"{Path(err['video']).stem} | {err['type']} | Gerçek: {err['true']} -> Tahmin: {err['pred']} (P={err['prob_violence']*100:.1f}%)"
            axes[r, 0].set_title(tag, loc="left", fontsize=9.5, fontweight="bold",
                                 color="#c02820" if err["type"] == "FN" else "#b36b00")
        fig.suptitle(f"CNN-BiGRU Test Kümesi Yanlış Sınıflandırmaları ({len(gru_errs)} / {len(test_items)})",
                     fontsize=12, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(RESULTS / "error_samples.png", dpi=130)
        plt.close(fig)

    print(f"error_analysis OK: baseline={len(base_errs)} err, gru={len(gru_errs)} err, fixed={len(summary['fixed_by_gru'])}, regressed={len(summary['regressed_by_gru'])}")


if __name__ == "__main__":
    main()
