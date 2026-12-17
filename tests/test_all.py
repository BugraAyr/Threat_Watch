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
    html, fig, gal, rows, rpt = app.run("x.mp4")
    assert "MODEL YOK" in html and fig is None and gal == [] and rows == [] and rpt is None


def test_app_analyze_with_checkpoint(tmp_path):
    for name in ("baseline", "gru"):
        d = tmp_path / name; d.mkdir()
        torch.save({"model": build(name, pretrained=False).state_dict()}, d / "best.pt")
    app._cache.clear()
    bgr_frames = [np.random.randint(0, 255, (CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8) for _ in range(64)]
    def loader(path):
        return bgr_frames, dict(frames=64, fps=8.0, duration=8.0, step=1)
    res = app.analyze("x.mp4", results_dir=tmp_path, loader=loader, compare=True)
    assert res["verdict"] in ("THREAT", "CLEAR") and len(res["probs"]) == 4
    assert res["alt_model"] == "baseline" and len(res["alt_probs"]) == 4
    assert 0.0 <= res["threat_ratio"] <= 1.0
    assert len(app.keyframe_gallery(res)) >= 1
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
    html, fig, gal, rows, rpt = app.run(None)
    assert "Video yüklenmedi" in html and fig is None and gal == [] and rows == [] and rpt is None
    d = tmp_path / "gru"; d.mkdir()
    torch.save({"model": build("gru", pretrained=False).state_dict()}, d / "best.pt")
    app._cache.clear()
    bgr_frames = [np.random.randint(0, 255, (CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8) for _ in range(32)]
    def loader(path):
        return bgr_frames, dict(frames=32, fps=8.0, duration=4.0, step=1)
    r_lo = app.analyze("x.mp4", results_dir=tmp_path, loader=loader, threshold=0.0, model_name="gru")
    r_hi = app.analyze("x.mp4", results_dir=tmp_path, loader=loader, threshold=1.01, model_name="gru")
    assert r_lo["verdict"] == "THREAT" and r_hi["verdict"] == "CLEAR" and r_lo["model"] == "gru"


def test_read_all_frames_and_zero_count_fallback(tmp_path, monkeypatch):
    import cv2, common
    vid_path = tmp_path / "sample.mp4"
    w = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    for i in range(24):
        w.write(np.full((120, 160, 3), (i * 10) % 255, dtype=np.uint8))
    w.release()

    frames, meta = common.read_all_frames(vid_path)
    assert len(frames) == 24 and meta["frames"] == 24 and 1.0 <= meta["fps"] <= 120.0

    # CAP_PROP_FRAME_COUNT <= 0 (tarayıcı webm kayıtları gibi) durumunda sıralı çözme yedeği
    real_vc = cv2.VideoCapture
    class ZeroCountCap:
        def __init__(self, p):
            self._cap = real_vc(p)
        def isOpened(self): return self._cap.isOpened()
        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            if prop == cv2.CAP_PROP_FPS:
                return 1000.0  # geçersiz fps -> sane_fps / POS_MSEC / 30 fallback
            return self._cap.get(prop)
        def read(self): return self._cap.read()
        def set(self, k, v): return self._cap.set(k, v)
        def release(self): return self._cap.release()

    monkeypatch.setattr(common.cv2, "VideoCapture", ZeroCountCap)
    clip, m2 = common.read_video_frames(vid_path, n=N_FRAMES)
    assert clip.shape == (N_FRAMES, CACHE_SIZE, CACHE_SIZE, 3)
    assert m2["frames"] == 24 and 1.0 <= m2["fps"] <= 120.0


def test_live_step_buffer_and_prediction(tmp_path):
    d = tmp_path / "gru"; d.mkdir()
    torch.save({"model": build("gru", pretrained=False).state_dict()}, d / "best.pt")
    app._cache.clear()
    st = app.new_live_state()
    rgb = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    for i in range(app.LIVE_MIN_FRAMES - 1):
        hud, svg, imgs, evs, st = app.live_step(rgb, st, threshold=0.0, model_choice="gru", results_dir=tmp_path)
        assert f"HAZIRLANIYOR {i + 1}/{app.LIVE_MIN_FRAMES}" in hud
        assert len(st["hist"]) == 0
    # 4. kareden itibaren hızlı tahmin + eşik 0.0 olduğu için otomatik olay/kare kaydı
    hud, svg, imgs, evs, st = app.live_step(rgb, st, threshold=0.0, model_choice="gru", results_dir=tmp_path)
    assert len(st["hist"]) == 1 and 0.0 <= st["hist"][0] <= 1.0
    assert "THREAT" in hud and "<svg" in svg
    assert len(evs) == 1 and len(imgs) == 1


def test_app_build_ui_if_gradio():
    gr = pytest.importorskip("gradio")
    demo = app.build_ui()
    assert isinstance(demo, gr.Blocks)
    kw = app.launch_kwargs()
    assert "css" in kw and "theme" in kw


def test_web_app_api_analyze_and_live(tmp_path, monkeypatch):
    fastapi_test = pytest.importorskip("fastapi.testclient")
    import cv2, soc_engine, web_app

    d = tmp_path / "gru"; d.mkdir()
    torch.save({"model": build("gru", pretrained=False).state_dict()}, d / "best.pt")
    app._cache.clear()
    monkeypatch.setattr(web_app, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(web_app, "INCIDENTS_DIR", tmp_path / "incidents")
    monkeypatch.setattr(soc_engine, "INCIDENTS_DIR", tmp_path / "incidents")
    monkeypatch.setattr(soc_engine, "FEEDBACK_DIR", tmp_path / "feedback")
    (tmp_path / "media").mkdir(); (tmp_path / "incidents").mkdir(); (tmp_path / "feedback").mkdir()

    fastapi_app = web_app.create_app(results_dir=tmp_path, db_path=tmp_path / "soc.db", auto_start_demo=False)
    client = fastapi_test.TestClient(fastapi_app)
    assert client.get("/").status_code == 200
    info = client.get("/api/info").json()
    assert info["active_model"] == "gru"

    # 1) Toplu adli tarama (batch NVR) + SQLite olay kaydı
    vid_path = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 120))
    for i in range(24):
        w.write(np.full((120, 160, 3), (i * 9) % 255, dtype=np.uint8))
    w.release()
    with open(vid_path, "rb") as f:
        r = client.post("/api/forensic/batch", files=[("files", ("in.mp4", f, "video/mp4"))],
                        data={"model": "gru", "threshold": "0.0", "n_windows": "4"})
    assert r.status_code == 200
    b = r.json()
    assert b["scanned"] == 1 and b["threats_found"] == 1

    # 2) Operatör triyajı: FALSE_ALARM -> MLOps feedback klasörüne kaydedilmeli
    evs = client.get("/api/events?status=OPEN").json()["events"]
    assert len(evs) >= 1
    ev_id = evs[0]["id"]
    tr = client.patch(f"/api/events/{ev_id}", json={"status": "FALSE_ALARM"}).json()
    assert tr["event"]["status"] == "FALSE_ALARM"
    assert (tmp_path / "feedback" / f"{ev_id}.json").exists()
    assert client.get("/api/events/export?fmt=csv").status_code == 200

    # 3) Canlı akış: boş siyah ekranda alarm ENGELİ + hareketli karede hızlı tahmin & olay kaydı
    ok, enc_blk = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
    assert ok
    for _ in range(app.LIVE_MIN_FRAMES):
        blk = client.post("/api/live/frame?session_id=blk&model=gru&threshold=0.5", content=enc_blk.tobytes()).json()
    assert blk["verdict"] == "CLEAR" and blk["gated"] == "BOŞ EKRAN"

    for i in range(app.LIVE_MIN_FRAMES):
        rng_img = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        _, enc = cv2.imencode(".jpg", rng_img)
        lr = client.post("/api/live/frame?session_id=t1&model=gru&threshold=0.0", content=enc.tobytes()).json()
        if i < app.LIVE_MIN_FRAMES - 1:
            assert lr["ready"] is False
    assert lr["ready"] is True and lr["verdict"] == "THREAT" and lr["event"] is not None

    # 4) Ayarlar & kamera ekle/kaldır
    cfg = client.post("/api/config", json={"threshold": 0.65, "smooth": 4}).json()
    assert cfg["threshold"] == 0.65 and cfg["smooth"] == 4
    cam = client.post("/api/cameras", json={"name": "TEST-CAM", "source": str(vid_path)}).json()
    assert cam["name"] == "TEST-CAM"
    assert client.delete(f"/api/cameras/{cam['id']}").status_code == 200
    fastapi_app.state.soc.shutdown()
