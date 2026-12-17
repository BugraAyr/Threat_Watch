"""Eğitim: --model baseline|gru. Her epoch checkpoint; en iyi val ayrı. AMP (CUDA varsa)."""
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, RESULTS, SEED, seed_everything, prepare
from models import build
from splits import load_splits, SPLIT_FILE


class CacheDS(torch.utils.data.Dataset):
    def __init__(self, items, cache):
        self.items, self.cache = items, Path(cache)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return torch.from_numpy(np.load(self.cache / p)), y


def run_epoch(model, loader, device, opt=None, scaler=None, amp=False, max_steps=None):
    train = opt is not None
    model.train(train)
    lossf = nn.CrossEntropyLoss()
    tot = corr = n = 0; loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for step, (x, y) in enumerate(loader):
            if max_steps and step >= max_steps:
                break
            x = prepare(x, train=train, device=device); y = y.to(device)
            with torch.autocast(device_type="cuda", enabled=amp):
                out = model(x); loss = lossf(out, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            b = len(y); n += b; loss_sum += loss.item() * b; corr += (out.argmax(1) == y).sum().item()
    if n == 0:
        raise RuntimeError("hiç örnek işlenmedi")
    return loss_sum / n, corr / n


def ckpt_dir(model_name, out_dir=None):
    return Path(out_dir) if out_dir else RESULTS / model_name


def train(model_name, epochs, resume=False, cache=CACHE, split_file=SPLIT_FILE, out_dir=None,
          batch=16, lr=3e-4, workers=0, pretrained=True, max_steps=None):
    seed_everything()
    sp = load_splits(split_file)
    if not sp["train"] or not sp["val"]:
        raise RuntimeError("train/val bölmesi boş; önbellek ve splits.py çıktısını kontrol edin")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    od = ckpt_dir(model_name, out_dir); od.mkdir(parents=True, exist_ok=True)
    tl = torch.utils.data.DataLoader(CacheDS(sp["train"], cache), batch_size=batch, shuffle=True,
                                     num_workers=workers, drop_last=len(sp["train"]) > batch)
    vl = torch.utils.data.DataLoader(CacheDS(sp["val"], cache), batch_size=batch, num_workers=workers)
    model = build(model_name, pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, hist = 0, -1.0, []
    last = od / "last.pt"
    if resume:
        if not last.exists():
            raise FileNotFoundError(f"--resume için {last} yok")
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, hist = ck["epoch"], ck["best_val_acc"], ck["history"]
    for ep in range(start, epochs):
        t0 = time.time()
        trl, tra = run_epoch(model, tl, device, opt, scaler, amp, max_steps)
        vll, vla = run_epoch(model, vl, device, amp=amp, max_steps=max_steps)
        hist.append(dict(epoch=ep + 1, train_loss=trl, train_acc=tra, val_loss=vll, val_acc=vla,
                         seconds=round(time.time() - t0, 1)))
        ck = dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep + 1, best_val_acc=max(best, vla),
                  history=hist, model_name=model_name)
        torch.save(ck, last)
        torch.save(ck, od / f"epoch_{ep + 1:03d}.pt")
        if vla > best:
            best = vla
            torch.save(dict(model=model.state_dict(), epoch=ep + 1, val_acc=vla, model_name=model_name),
                       od / "best.pt")
        (od / "history.json").write_text(json.dumps(hist, indent=1))
        with open(od / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
        print(hist[-1], flush=True)
    if not (od / "best.pt").exists():
        raise RuntimeError("best.pt üretilmedi (epoch çalışmadı?)")
    return od


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "gru"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    train(a.model, a.epochs, a.resume, batch=a.batch, lr=a.lr, workers=a.workers)
