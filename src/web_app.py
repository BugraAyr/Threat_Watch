"""THREAT WATCH — FastAPI + HTML5 Canlı Video ve Kamera Analiz Sunucusu.
- Akıcı 30 FPS tarayıcı kamerası + hafif HTTP/binary GPU çıkarımı + otomatik .mp4 tehdit klibi kaydı.
- Senkronize HTML5 video oynatıcı + tıklanabilir zaman çizelgesi + tehdit aralığı klip dışa aktarma.
"""
import datetime
import json
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

sys.path.insert(0, str(Path(__file__).parent))
from app import (
    LIVE_MIN_FRAMES,
    MAX_WINDOWS,
    MODEL_PREF,
    THRESHOLD,
    NoCheckpoint,
    device_name,
    find_checkpoint,
    find_sample,
    load,
    load_metrics,
    predict_clip,
)
from common import CACHE_SIZE, DATA, N_FRAMES, read_all_frames, sample_window, uniform_indices

STATIC_DIR = Path(__file__).parent / "static"
MEDIA_DIR = DATA / "web_media"
INCIDENTS_DIR = DATA / "incidents"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)

LIVE_COOLDOWN = 3.0        # aynı canlı olay için tekrar klip kaydı bekleme süresi (sn)
LIVE_CLIP_FRAMES = 20      # canlı olayda kaydedilecek son ~5 saniyelik kare sayısı

_live_sessions: dict[str, dict] = {}
_incidents_index: list[dict] = []


def _save_clip_mp4(bgr_frames, fps, out_path: Path):
    """BGR kare listesini tarayıcı dostu .mp4 olarak kaydeder."""
    if not bgr_frames:
        return False
    h, w = bgr_frames[0].shape[:2]
    fps = float(fps) if 1.0 <= (fps or 0) <= 60.0 else 15.0
    for fourcc_name in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc_name), fps, (w, h))
        if writer.isOpened():
            for fr in bgr_frames:
                if fr.shape[:2] != (h, w):
                    fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(fr)
            writer.release()
            if out_path.exists() and out_path.stat().st_size > 200:
                return True
    return False


def _save_thumb(bgr_frame, out_path: Path, max_w=360):
    h, w = bgr_frame.shape[:2]
    if w > max_w:
        bgr_frame = cv2.resize(bgr_frame, (max_w, max(1, int(h * max_w / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def _register_incident(entry: dict):
    _incidents_index.insert(0, entry)
    del _incidents_index[40:]


def _available_samples():
    out = []
    for sid, folder, fname, label in [
        ("V_121", "Violence", "V_121.mp4", "Şiddet Örneği (V_121)"),
        ("NV_15", "NonViolence", "NV_15.mp4", "Normal Örnek (NV_15)"),
    ]:
        p = find_sample(folder, fname)
        if p:
            out.append({"id": sid, "label": label, "path": p})
    return out


def _sample_path(sample_id: str) -> Path:
    for s in _available_samples():
        if s["id"] == sample_id:
            return Path(s["path"])
    raise HTTPException(status_code=404, detail=f"Örnek video bulunamadı: {sample_id}")


def _merge_threat_segments(windows, threshold):
    segs = []
    for w in windows:
        if w["prob"] >= threshold:
            if segs and w["t_start"] <= segs[-1]["end"] + 0.35:
                segs[-1]["end"] = max(segs[-1]["end"], w["t_end"])
                if w["prob"] > segs[-1]["max_prob"]:
                    segs[-1]["max_prob"] = w["prob"]
                    segs[-1]["peak_frame"] = w["mid_frame"]
                segs[-1]["end_frame"] = w["end_frame"]
            else:
                segs.append({
                    "start": w["t_start"],
                    "end": w["t_end"],
                    "max_prob": w["prob"],
                    "start_frame": w["start_frame"],
                    "end_frame": w["end_frame"],
                    "peak_frame": w["mid_frame"],
                })
    return segs


def create_app(results_dir=None) -> FastAPI:
    app = FastAPI(title="THREAT WATCH")

    @app.get("/", response_class=HTMLResponse)
    def index():
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="static/index.html bulunamadı")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/info")
    def api_info():
        active, _ = find_checkpoint(results_dir)
        avail = [m for m in MODEL_PREF if find_checkpoint(results_dir, model_name=m)[1] is not None]
        return {
            "active_model": active,
            "available_models": avail,
            "device": device_name().upper(),
            "metrics": load_metrics(results_dir),
            "samples": [{"id": s["id"], "label": s["label"]} for s in _available_samples()],
            "incidents_count": len(_incidents_index),
        }

    @app.get("/api/sample/{sample_id}")
    def api_sample(sample_id: str):
        p = _sample_path(sample_id)
        return FileResponse(str(p), media_type="video/mp4", filename=p.name)

    @app.get("/api/media/{filename}")
    def api_media(filename: str):
        safe = Path(filename).name
        p = MEDIA_DIR / safe
        if not p.exists():
            raise HTTPException(status_code=404, detail="Medya bulunamadı")
        mt = "video/webm" if p.suffix.lower() == ".webm" else "video/mp4"
        return FileResponse(str(p), media_type=mt, filename=safe)

    @app.get("/api/incidents")
    def api_incidents():
        return {"incidents": _incidents_index}

    @app.get("/api/incidents/{filename}")
    def api_incident_file(filename: str, download: int = Query(0)):
        safe = Path(filename).name
        p = INCIDENTS_DIR / safe
        if not p.exists():
            raise HTTPException(status_code=404, detail="Dosya bulunamadı")
        mt = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "video/mp4"
        headers = {"Content-Disposition": f'attachment; filename="{safe}"'} if download else None
        return FileResponse(str(p), media_type=mt, filename=safe, headers=headers)

    @app.delete("/api/incidents/{incident_id}")
    def api_delete_incident(incident_id: str):
        for i, item in enumerate(_incidents_index):
            if item["id"] == incident_id:
                for key in ("thumb_file", "clip_file"):
                    if item.get(key):
                        (INCIDENTS_DIR / item[key]).unlink(missing_ok=True)
                _incidents_index.pop(i)
                return {"ok": True}
        raise HTTPException(status_code=404, detail="Olay bulunamadı")

    @app.post("/api/analyze")
    async def api_analyze(
        file: UploadFile | None = File(default=None),
        sample_id: str | None = Form(default=None),
        model: str = Form(default="auto"),
        threshold: float = Form(default=THRESHOLD),
        n_windows: int = Form(default=MAX_WINDOWS),
        compare: bool = Form(default=False),
        save_clips: bool = Form(default=True),
    ):
        if file is not None:
            ext = Path(file.filename or "upload.mp4").suffix.lower() or ".mp4"
            if ext not in (".mp4", ".webm", ".avi", ".mov", ".mkv"):
                ext = ".mp4"
            fid = f"vid_{uuid.uuid4().hex[:10]}{ext}"
            video_path = MEDIA_DIR / fid
            video_path.write_bytes(await file.read())
            video_url = f"/api/media/{fid}"
            source_name = file.filename or fid
        elif sample_id:
            video_path = _sample_path(sample_id)
            video_url = f"/api/sample/{sample_id}"
            source_name = video_path.name
        else:
            raise HTTPException(status_code=400, detail="Video dosyası veya örnek kimliği gerekli")

        m_name = None if model == "auto" else model
        try:
            active_name, mdl = load(results_dir, model_name=m_name)
        except NoCheckpoint as e:
            raise HTTPException(status_code=503, detail=str(e))

        alt_name, alt_mdl = None, None
        if compare:
            other = "baseline" if active_name == "gru" else "gru"
            if find_checkpoint(results_dir, model_name=other)[1] is not None:
                alt_name, alt_mdl = load(results_dir, model_name=other)

        try:
            frames, meta = read_all_frames(video_path)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Video çözülemedi: {e}")

        kept = len(frames)
        fps = meta.get("fps") or 30.0
        step = meta.get("step", 1) or 1
        duration = float(meta.get("duration") or (meta.get("frames", kept * step) / fps))
        nw = max(1, min(int(n_windows), kept // N_FRAMES or 1))
        edges = np.linspace(0, kept, nw + 1).astype(int)

        windows = []
        probs, alt_probs = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            a, b = int(a), max(int(b), int(a) + 1)
            clip = sample_window(frames, a, b)
            p = float(predict_clip(mdl, clip))
            probs.append(p)
            ap = None
            if alt_mdl is not None:
                ap = float(predict_clip(alt_mdl, clip))
                alt_probs.append(ap)
            windows.append({
                "t_start": round(float(a * step / fps), 2),
                "t_end": round(float(b * step / fps), 2),
                "t_mid": round(float((a + b) / 2 * step / fps), 2),
                "prob": round(p, 4),
                "alt_prob": round(ap, 4) if ap is not None else None,
                "start_frame": a,
                "end_frame": b,
                "mid_frame": min(kept - 1, (a + b) // 2),
            })

        mx = max(probs)
        thr = float(threshold)
        verdict = "THREAT" if mx >= thr else "CLEAR"

        # Tehdit aralıklarını birleştir ve isteğe bağlı .mp4 klip + küçük resim kaydet
        raw_segs = _merge_threat_segments(windows, thr)
        segments_out = []
        for idx, seg in enumerate(raw_segs[:6]):
            seg_item = {
                "start": seg["start"],
                "end": seg["end"],
                "max_prob": round(seg["max_prob"], 4),
                "thumb_url": None,
                "clip_url": None,
            }
            if save_clips:
                inc_id = f"vid_{uuid.uuid4().hex[:8]}"
                thumb_file = f"{inc_id}.jpg"
                clip_file = f"{inc_id}.mp4"
                _save_thumb(frames[seg["peak_frame"]], INCIDENTS_DIR / thumb_file)
                seg_item["thumb_url"] = f"/api/incidents/{thumb_file}"
                clip_frames = frames[seg["start_frame"]:min(kept, seg["end_frame"] + 1)]
                if _save_clip_mp4(clip_frames, fps / step, INCIDENTS_DIR / clip_file):
                    seg_item["clip_url"] = f"/api/incidents/{clip_file}"
                _register_incident({
                    "id": inc_id,
                    "source": source_name,
                    "mode": "video",
                    "time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "range": f"{seg['start']:.1f}s – {seg['end']:.1f}s",
                    "prob": round(seg["max_prob"], 4),
                    "model": active_name,
                    "thumb_file": thumb_file,
                    "clip_file": clip_file if seg_item["clip_url"] else None,
                    "thumb_url": seg_item["thumb_url"],
                    "clip_url": seg_item["clip_url"],
                })
            segments_out.append(seg_item)

        clean_windows = [{k: v for k, v in w.items() if not k.endswith("_frame")} for w in windows]
        out = {
            "source": source_name,
            "video_url": video_url,
            "model": active_name,
            "alt_model": alt_name,
            "duration": round(duration, 2),
            "fps": round(float(fps), 1),
            "threshold": thr,
            "max_prob": round(mx, 4),
            "mean_prob": round(float(np.mean(probs)), 4),
            "threat_ratio": round(float(np.mean(np.array(probs) >= thr)), 4),
            "verdict": verdict,
            "windows": clean_windows,
            "segments": segments_out,
        }
        if alt_name:
            out["alt_max_prob"] = round(max(alt_probs), 4)
            out["alt_verdict"] = "THREAT" if max(alt_probs) >= thr else "CLEAR"
        return JSONResponse(out)

    @app.post("/api/live/frame")
    async def api_live_frame(
        request: Request,
        session_id: str = Query(default="default"),
        model: str = Query(default="auto"),
        threshold: float = Query(default=THRESHOLD),
        smooth: int = Query(default=3),
    ):
        raw = await request.body()
        if not raw:
            raise HTTPException(status_code=400, detail="Boş kare")
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=422, detail="Kare çözülemedi")

        m_name = None if model == "auto" else model
        try:
            active_name, mdl = load(results_dir, model_name=m_name)
        except NoCheckpoint as e:
            raise HTTPException(status_code=503, detail=str(e))

        st = _live_sessions.setdefault(session_id, {
            "buf_rgb": [], "buf_bgr": [], "raw_hist": [], "last_event_t": 0.0, "t0": time.time(),
        })
        rgb_small = cv2.cvtColor(
            cv2.resize(bgr, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        st["buf_rgb"].append(rgb_small)
        st["buf_rgb"] = st["buf_rgb"][-N_FRAMES:]
        st["buf_bgr"].append(bgr)
        st["buf_bgr"] = st["buf_bgr"][-LIVE_CLIP_FRAMES:]

        n_buf = len(st["buf_rgb"])
        if n_buf < LIVE_MIN_FRAMES:
            return {
                "ready": False,
                "buffer": n_buf,
                "min_frames": LIVE_MIN_FRAMES,
                "target_frames": N_FRAMES,
                "model": active_name,
            }

        buf = st["buf_rgb"]
        if len(buf) < N_FRAMES:
            idx = uniform_indices(len(buf), N_FRAMES)
            clip = np.stack([buf[int(i)] for i in idx])
        else:
            clip = np.stack(buf)

        p_raw = float(predict_clip(mdl, clip))
        st["raw_hist"] = (st["raw_hist"] + [p_raw])[-60:]
        sm = max(1, min(int(smooth), 10))
        p = float(np.mean(st["raw_hist"][-sm:]))
        thr = float(threshold)
        verdict = "THREAT" if p >= thr else "CLEAR"

        event = None
        now = time.time()
        if verdict == "THREAT" and (now - st["last_event_t"]) >= LIVE_COOLDOWN:
            st["last_event_t"] = now
            inc_id = f"live_{uuid.uuid4().hex[:8]}"
            thumb_file = f"{inc_id}.jpg"
            clip_file = f"{inc_id}.mp4"
            _save_thumb(bgr, INCIDENTS_DIR / thumb_file)
            saved_clip = _save_clip_mp4(st["buf_bgr"], 4.0, INCIDENTS_DIR / clip_file)
            event = {
                "id": inc_id,
                "source": "Canlı Kamera",
                "mode": "live",
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "range": f"son {len(st['buf_bgr'])/4.0:.1f} sn",
                "prob": round(p, 4),
                "model": active_name,
                "thumb_file": thumb_file,
                "clip_file": clip_file if saved_clip else None,
                "thumb_url": f"/api/incidents/{thumb_file}",
                "clip_url": f"/api/incidents/{clip_file}" if saved_clip else None,
            }
            _register_incident(event)

        return {
            "ready": True,
            "prob": round(p, 4),
            "raw_prob": round(p_raw, 4),
            "verdict": verdict,
            "buffer": n_buf,
            "target_frames": N_FRAMES,
            "model": active_name,
            "event": event,
        }

    @app.post("/api/live/reset")
    def api_live_reset(session_id: str = Query(default="default")):
        _live_sessions.pop(session_id, None)
        return {"ok": True}

    return app


app = create_app()


if __name__ == "__main__":
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7865)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
