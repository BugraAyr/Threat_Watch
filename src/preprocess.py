"""Videolardan 16 kare çıkarıp data/cache altına .npy olarak yazar.
Video bazında atlanabilir: .npy ya da .fail varsa tekrar işlenmez. Okunamayanlar .fail olarak sayılır."""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, RAW, read_video_frames, CLASSES


VIDEO_EXTS = {".mp4", ".avi"}


def find_videos():
    vids = []
    for p in sorted(q for q in RAW.rglob("*") if q.is_file() and q.suffix.lower() in VIDEO_EXTS):
        lab = [c for c in CLASSES if c.lower() in [q.lower() for q in p.parts]]
        if lab:
            vids.append((p, lab[0]))
    return vids


def process(args):
    p, lab = args
    out = CACHE / lab / (p.stem + ".npy")
    if out.exists() or out.with_suffix(".fail").exists():
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fr, meta = read_video_frames(p)
        meta["bytes"] = p.stat().st_size
        meta["src"] = str(p.relative_to(RAW))
        np.save(out, fr)
        out.with_suffix(".json").write_text(json.dumps(meta))
        return "ok"
    except Exception as e:  # sessiz atlama yok: .fail dosyası sayılır
        out.with_suffix(".fail").write_text(f"{p}: {e}")
        return "fail"


if __name__ == "__main__":
    vids = find_videos()
    print("bulunan video:", len(vids))
    with Pool(6) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(process, vids, chunksize=4)):
            res.append(r)
            if i % 100 == 0:
                print(i, flush=True)
    print({k: res.count(k) for k in set(res)})
