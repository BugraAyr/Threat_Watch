"""Önbellekten video bazında, sınıf dengeli, sabit tohumlu 70/15/15 bölme. json'a yazar.
Birim = video (bir .npy); bir videonun kareleri hep aynı bölmede kalır."""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, DATA, CLASSES, SEED

SPLIT_FILE = DATA / "splits.json"


def list_cache(cache=CACHE):
    """{sınıf: [göreli yol 'Sınıf/ad.npy', ...]} sıralı."""
    return {c: sorted(f"{c}/{p.name}" for p in (Path(cache) / c).glob("*.npy")) for c in CLASSES}


def make_splits(items_by_class, seed=SEED, ratios=(0.70, 0.15, 0.15)):
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for c in sorted(items_by_class):
        items = sorted(items_by_class[c])
        rng.shuffle(items)
        n = len(items)
        n_tr = round(n * ratios[0]); n_va = round(n * ratios[1])
        out["train"] += [(p, CLASSES.index(c)) for p in items[:n_tr]]
        out["val"] += [(p, CLASSES.index(c)) for p in items[n_tr:n_tr + n_va]]
        out["test"] += [(p, CLASSES.index(c)) for p in items[n_tr + n_va:]]
    for k in out:
        out[k].sort()
    return {k: [[p, y] for p, y in v] for k, v in out.items()}


def check_no_leak(sp):
    seen = {}
    for k, v in sp.items():
        for p, _ in v:
            if p in seen:
                raise AssertionError(f"{p} hem {seen[p]} hem {k} içinde")
            seen[p] = k
    return True


def save_splits(sp, path=SPLIT_FILE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"seed": SEED, "classes": CLASSES, "splits": sp}, indent=1))


def load_splits(path=SPLIT_FILE):
    d = json.loads(Path(path).read_text())
    return d["splits"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE)); ap.add_argument("--out", default=str(SPLIT_FILE))
    a = ap.parse_args()
    items = list_cache(a.cache)
    if sum(len(v) for v in items.values()) == 0:
        sys.exit(f"HATA: önbellek boş ({a.cache}); önce src/preprocess.py çalıştırın")
    if any(len(v) < 3 for v in items.values()):
        sys.exit(f"HATA: sınıf başına en az 3 video gerekir: { {k: len(v) for k, v in items.items()} }")
    sp = make_splits(items); check_no_leak(sp); save_splits(sp, a.out)
    print({k: len(v) for k, v in sp.items()}, "->", a.out)
