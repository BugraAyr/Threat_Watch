"""Test bölmesinde değerlendirme: metrikler, karışıklık matrisi, ROC. results/metrics.json'a ekler."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, RESULTS, CLASSES, prepare
from models import build
from splits import load_splits, SPLIT_FILE
from train import CacheDS


def load_model(model_name, ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device)
    m = build(model_name, pretrained=False)
    m.load_state_dict(ck["model"]); return m.to(device).eval()


@torch.no_grad()
def predict(model, items, cache, device, batch=16):
    dl = torch.utils.data.DataLoader(CacheDS(items, cache), batch_size=batch)
    ys, ps = [], []
    for x, y in dl:
        ps.append(torch.softmax(model(prepare(x, device=device)), 1)[:, 1].cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def evaluate(model_name, cache=CACHE, split_file=SPLIT_FILE, out_dir=None, results_dir=RESULTS, ckpt=None):
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                                 roc_curve, roc_auc_score)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    od = Path(out_dir) if out_dir else RESULTS / model_name
    ckpt = Path(ckpt) if ckpt else od / "best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint yok: {ckpt}; önce train.py çalıştırın")
    sp = load_splits(split_file)
    if not sp["test"]:
        raise RuntimeError("test bölmesi boş")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y, p = predict(load_model(model_name, ckpt, device), sp["test"], cache, device)
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    res = dict(n_test=int(len(y)), accuracy=float(accuracy_score(y, pred)), precision=float(pr),
               recall=float(rc), f1=float(f1), confusion_matrix=cm.tolist(),
               roc_auc=float(roc_auc_score(y, p)) if len(set(y)) == 2 else None)
    od.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout(); fig.savefig(od / "confusion_matrix.png", dpi=120); plt.close(fig)
    if res["roc_auc"] is not None:
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(4, 4)); ax.plot(fpr, tpr, label=f"AUC={res['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend()
        fig.tight_layout(); fig.savefig(od / "roc.png", dpi=120); plt.close(fig)
    mp = Path(results_dir) / "metrics.json"
    allm = json.loads(mp.read_text()) if mp.exists() else {}
    allm[model_name] = res
    Path(results_dir).mkdir(parents=True, exist_ok=True); mp.write_text(json.dumps(allm, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=["baseline", "gru"], required=True)
    print(json.dumps(evaluate(ap.parse_args().model), indent=1))
