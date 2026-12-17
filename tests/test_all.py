import json
from pathlib import Path

import numpy as np
import pytest
import torch

import app, splits, train
from common import CLASSES, N_FRAMES, CACHE_SIZE, CROP, prepare
from models import build


def fake_cache(root, n_per_class=10):
    for c in CLASSES:
        (root / c).mkdir(parents=True)
        for i in range(n_per_class):
            np.save(root / c / f"v{i}.npy", np.random.randint(0, 255, (N_FRAMES, CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8))


def test_splits_no_leak_balanced_deterministic(tmp_path):
    fake_cache(tmp_path / "cache", 20)
    items = splits.list_cache(tmp_path / "cache")
    a = splits.make_splits(items); b = splits.make_splits(items)
    assert a == b
    assert splits.check_no_leak(a)
    assert len(a["train"]) == 28 and len(a["val"]) == 6 and len(a["test"]) == 6
    for k in a:  # sınıf dengesi
        ys = [y for _, y in a[k]]
        assert abs(ys.count(0) - ys.count(1)) <= 0
    sp = {"train": [["a", 0]], "val": [["a", 1]], "test": []}
    with pytest.raises(AssertionError):
        splits.check_no_leak(sp)
    splits.save_splits(a, tmp_path / "s.json")
    assert splits.load_splits(tmp_path / "s.json") == a


@pytest.mark.parametrize("name", ["baseline", "gru"])
def test_model_forward_shape(name):
    m = build(name, pretrained=False).eval()
    x = torch.randn(2, N_FRAMES, 3, CROP, CROP)
    with torch.no_grad():
        assert m(x).shape == (2, 2)


def test_prepare_shape():
    u8 = np.random.randint(0, 255, (2, N_FRAMES, CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    assert prepare(u8).shape == (2, N_FRAMES, 3, CROP, CROP)
    assert prepare(u8, train=True).shape == (2, N_FRAMES, 3, CROP, CROP)


def test_train_smoke_and_resume(tmp_path):
    fake_cache(tmp_path / "cache", 6)
    sp = splits.make_splits(splits.list_cache(tmp_path / "cache"))
    splits.save_splits(sp, tmp_path / "s.json")
    kw = dict(cache=tmp_path / "cache", split_file=tmp_path / "s.json", out_dir=tmp_path / "out",
              batch=4, pretrained=False, max_steps=1)
    od = train.train("baseline", 1, **kw)
    for f in ["last.pt", "best.pt", "epoch_001.pt", "history.json", "history.csv"]:
        assert (od / f).exists()
    train.train("baseline", 2, resume=True, **kw)
    assert len(json.loads((od / "history.json").read_text())) == 2
    # karşı parça: app/evaluate'in okuduğu best.pt yüklenir
    ck = torch.load(od / "best.pt", map_location="cpu")
    build("baseline", pretrained=False).load_state_dict(ck["model"])


def test_train_empty_cache_fails(tmp_path):
    splits.save_splits({"train": [], "val": [], "test": []}, tmp_path / "s.json")
    with pytest.raises(RuntimeError):
        train.train("baseline", 1, split_file=tmp_path / "s.json", out_dir=tmp_path / "o", pretrained=False)


def test_resume_without_checkpoint_fails(tmp_path):
    fake_cache(tmp_path / "cache", 6)
    splits.save_splits(splits.make_splits(splits.list_cache(tmp_path / "cache")), tmp_path / "s.json")
    with pytest.raises(FileNotFoundError):
        train.train("baseline", 1, resume=True, cache=tmp_path / "cache", split_file=tmp_path / "s.json",
                    out_dir=tmp_path / "o", pretrained=False)


def test_app_no_checkpoint(tmp_path, monkeypatch):
    with pytest.raises(app.NoCheckpoint):
        app.analyze("x.mp4", results_dir=tmp_path)
    monkeypatch.setattr(app, "RESULTS", tmp_path)
    html, fig, rows = app.run("x.mp4")
    assert "MODEL YOK" in html and fig is None and rows == []


def test_app_analyze_with_checkpoint(tmp_path):
    d = tmp_path / "baseline"; d.mkdir()
    torch.save({"model": build("baseline", pretrained=False).state_dict()}, d / "best.pt")
    app._cache.clear()
    frames = np.random.randint(0, 255, (N_FRAMES, CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    def reader(path, n=N_FRAMES, start=0, end=None):
        return frames[:n] if n != N_FRAMES else frames, dict(frames=64, fps=8.0)
    res = app.analyze("x.mp4", results_dir=tmp_path, reader=reader)
    assert res["verdict"] in ("THREAT", "CLEAR") and len(res["probs"]) == 4
    assert app.timeline_figure(res) is not None


def test_find_videos_mp4_and_avi_case_insensitive(tmp_path, monkeypatch):
    import preprocess
    for rel in ["Violence/a.mp4", "NonViolence/b.AVI", "NonViolence/c.txt"]:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    monkeypatch.setattr(preprocess, "RAW", tmp_path)
    got = preprocess.find_videos()
    assert [(p.name, l) for p, l in got] == [("b.AVI", "NonViolence"), ("a.mp4", "Violence")] or \
        sorted((p.name, l) for p, l in got) == [("a.mp4", "Violence"), ("b.AVI", "NonViolence")]
    assert len(got) == 2


def test_evaluate_smoke(tmp_path):
    import evaluate
    fake_cache(tmp_path / "cache", 6)
    sp = splits.make_splits(splits.list_cache(tmp_path / "cache"))
    splits.save_splits(sp, tmp_path / "s.json")
    od = tmp_path / "res" / "baseline"
    od.mkdir(parents=True)
    torch.save({"model": build("baseline", pretrained=False).state_dict()}, od / "best.pt")
    res = evaluate.evaluate("baseline", cache=tmp_path / "cache", split_file=tmp_path / "s.json",
                            out_dir=od, results_dir=tmp_path / "res")
    assert res["n_test"] == len(sp["test"])
    assert 0.0 <= res["accuracy"] <= 1.0
    assert (od / "confusion_matrix.png").exists()
    assert (od / "roc.png").exists()
    saved = json.loads((tmp_path / "res" / "metrics.json").read_text())
    assert "baseline" in saved and saved["baseline"]["n_test"] == res["n_test"]


def test_app_threshold_and_standby(tmp_path):
    assert "STANDBY" in app.hud_html()
    html, fig, rows = app.run(None)
    assert "Video yüklenmedi" in html and fig is None and rows == []
    d = tmp_path / "gru"; d.mkdir()
    torch.save({"model": build("gru", pretrained=False).state_dict()}, d / "best.pt")
    app._cache.clear()
    frames = np.random.randint(0, 255, (N_FRAMES, CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    def reader(path, n=N_FRAMES, start=0, end=None):
        return frames[:n] if n != N_FRAMES else frames, dict(frames=32, fps=8.0)
    r_lo = app.analyze("x.mp4", results_dir=tmp_path, reader=reader, threshold=0.0, model_name="gru")
    r_hi = app.analyze("x.mp4", results_dir=tmp_path, reader=reader, threshold=1.01, model_name="gru")
    assert r_lo["verdict"] == "THREAT" and r_hi["verdict"] == "CLEAR" and r_lo["model"] == "gru"


def test_app_build_ui_if_gradio():
    gr = pytest.importorskip("gradio")
    demo = app.build_ui()
    assert isinstance(demo, gr.Blocks)
