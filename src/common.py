"""Ortak sabitler ve ön işleme. Eğitim, değerlendirme ve app.py aynı fonksiyonları kullanır."""
import random
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
CKPT = DATA / "ckpt"
RESULTS = ROOT / "results"

N_FRAMES = 16      # video başına kare sayısı
CACHE_SIZE = 128   # önbellek karesi: 128x128
CROP = 112         # model girişi: 112x112
SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ["NonViolence", "Violence"]  # indeks 0 / 1


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def uniform_indices(total, n=N_FRAMES):
    """Eşit aralıklı n kare indeksi (her aralığın ortası)."""
    return np.clip(((np.arange(n) + 0.5) * total / n).astype(int), 0, max(total - 1, 0))


def frames_from_bgr_list(frames_bgr):
    """BGR kare listesi -> (T,128,128,3) uint8 RGB. Tek yeniden boyutlandırma yolu."""
    out = [cv2.cvtColor(cv2.resize(f, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB) for f in frames_bgr]
    return np.stack(out).astype(np.uint8)


def read_video_frames(path, n=N_FRAMES, start=0, end=None):
    """Videodan [start,end) kare aralığında eşit aralıklı n kare okur.
    Döner: (frames uint8 (n,128,128,3), meta dict). Okunamazsa ValueError."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("açılamadı")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0:
        cap.release(); raise ValueError("kare sayısı 0")
    end = total if end is None else min(end, total)
    idx = start + uniform_indices(end - start, n)
    frames, last = [], None
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            if last is None:
                cap.release(); raise ValueError(f"kare {i} okunamadı")
            fr = last
        frames.append(fr); last = fr
    cap.release()
    meta = dict(frames=total, fps=float(fps), duration=float(total / fps) if fps else None, width=w, height=h)
    return frames_from_bgr_list(frames), meta


def prepare(frames_u8, train=False, device="cpu"):
    """(B,T,128,128,3) ya da (T,...) uint8 -> (B,T,3,112,112) float normalize.
    train=True: rastgele kırpma, yatay çevirme, parlaklık/kontrast (video bazında tutarlı)."""
    x = torch.as_tensor(frames_u8).to(device)
    if x.dim() == 4:
        x = x[None]
    x = x.permute(0, 1, 4, 2, 3).float() / 255.0  # B,T,C,H,W
    B = x.shape[0]
    if train:
        outs = []
        for b in range(B):
            i = random.randint(0, CACHE_SIZE - CROP); j = random.randint(0, CACHE_SIZE - CROP)
            v = x[b, :, :, i:i + CROP, j:j + CROP]
            if random.random() < 0.5:
                v = v.flip(-1)
            v = (v - 0.5) * random.uniform(0.75, 1.25) + 0.5 + random.uniform(-0.1, 0.1)
            outs.append(v.clamp(0, 1))
        x = torch.stack(outs)
    else:
        o = (CACHE_SIZE - CROP) // 2
        x = x[..., o:o + CROP, o:o + CROP]
    m = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 1, 3, 1, 1)
    return (x - m) / s
