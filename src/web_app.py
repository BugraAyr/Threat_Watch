"""THREAT WATCH — AI Güvenlik Operasyon Merkezi (SOC / AI-VMS) FastAPI Sunucusu.
- Çoklu kamera 2x2 komuta duvarı (RTSP / IP kamera / simüle CCTV MJPEG akışı + tarayıcı webcam).
- Kalıcı SQLite alarm merkezi (OPEN / CONFIRMED / FALSE_ALARM / RESOLVED triyaj + MLOps geri bildirim).
- Toplu NVR / adli video tarayıcı ve Webhook (Discord / Slack / HTTP) entegrasyonu.
"""
import csv
import datetime
import io
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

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
from soc_engine import (
    INCIDENTS_DIR,
    SOC_DB,
    SOCManager,
    _GPU_LOCK,
    save_clip_mp4,
    save_thumb,
    send_webhook_async,
)

STATIC_DIR = Path(__file__).parent / "static"
MEDIA_DIR = DATA / "web_media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)

LIVE_COOLDOWN = 5.0
LIVE_CLIP_FRAMES = 20
LIVE_DEFAULT_THR = 0.80
LIVE_CONFIRM_STREAK = 3      # tek anlık sıçrama yerine 3 ardışık ölçüm eşiği aşmalı
MIN_STD = 8.0                # boş / tek renk (siyah/beyaz) ekran filtresi
MIN_MOTION = 3.0             # hareketsiz sahne filtresi (ardışık kare ort. mutlak farkı)


class CameraCreate(BaseModel):
    name: str
    source: str
    location: str = ""


class EventUpdate(BaseModel):
    status: str
    note: str | None = None


class ConfigUpdate(BaseModel):
    threshold: float | None = None
    smooth: int | None = None
    cooldown: float | None = None
    model: str | None = None
    webhook_url: str | None = None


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
                    "start": w["t_start"], "end": w["t_end"], "max_prob": w["prob"],
                    "start_frame": w["start_frame"], "end_frame": w["end_frame"], "peak_frame": w["mid_frame"],
                })
    return segs


def _scan_single_video(video_path: Path, source_name: str, video_url: str, results_dir,
                       model_choice, threshold: float, n_windows: int, compare: bool,
                       save_clips: bool, store, cam_id="forensic", cam_name=None):
    m_name = None if model_choice == "auto" else model_choice
    active_name, mdl = load(results_dir, model_name=m_name)
    alt_name, alt_mdl = None, None
    if compare:
        other = "baseline" if active_name == "gru" else "gru"
        if find_checkpoint(results_dir, model_name=other)[1] is not None:
            alt_name, alt_mdl = load(results_dir, model_name=other)

    frames, meta = read_all_frames(video_path)
    kept = len(frames)
    fps = meta.get("fps") or 30.0
    step = meta.get("step", 1) or 1
    duration = float(meta.get("duration") or (meta.get("frames", kept * step) / fps))
    nw = max(1, min(int(n_windows), kept // N_FRAMES or 1))
    edges = np.linspace(0, kept, nw + 1).astype(int)

    windows, probs, alt_probs = [], [], []
    with _GPU_LOCK:
        for a, b in zip(edges[:-1], edges[1:]):
            a, b = int(a), max(int(b), int(a) + 1)
            clip = sample_window(frames, a, b)
            p = float(predict_clip(mdl, clip))
            probs.append(p)
            ap = float(predict_clip(alt_mdl, clip)) if alt_mdl is not None else None
            if ap is not None:
                alt_probs.append(ap)
            windows.append({
                "t_start": round(float(a * step / fps), 2),
                "t_end": round(float(b * step / fps), 2),
                "t_mid": round(float((a + b) / 2 * step / fps), 2),
                "prob": round(p, 4),
                "alt_prob": round(ap, 4) if ap is not None else None,
                "start_frame": a, "end_frame": b, "mid_frame": min(kept - 1, (a + b) // 2),
            })

    mx = max(probs)
    thr = float(threshold)
    verdict = "THREAT" if mx >= thr else "CLEAR"
    raw_segs = _merge_threat_segments(windows, thr)
    segments_out = []
    for seg in raw_segs[:5]:
        seg_item = {
            "start": seg["start"], "end": seg["end"], "max_prob": round(seg["max_prob"], 4),
            "thumb_url": None, "clip_url": None,
        }
        if save_clips:
            ev_id = f"for_{uuid.uuid4().hex[:8]}"
            thumb_file = f"{ev_id}.jpg"
            clip_file = f"{ev_id}.mp4"
            save_thumb(frames[seg["peak_frame"]], INCIDENTS_DIR / thumb_file)
            seg_item["thumb_url"] = f"/api/incidents/{thumb_file}"
            clip_frames = frames[seg["start_frame"]:min(kept, seg["end_frame"] + 1)]
            if save_clip_mp4(clip_frames, fps / step, INCIDENTS_DIR / clip_file):
                seg_item["clip_url"] = f"/api/incidents/{clip_file}"
            store.add_event({
                "id": ev_id,
                "camera_id": cam_id,
                "camera_name": cam_name or f"ARŞİV · {source_name}",
                "mode": "forensic",
                "status": "OPEN",
                "prob": round(seg["max_prob"], 4),
                "model": active_name,
                "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "time_range": f"{seg['start']:.1f}s – {seg['end']:.1f}s",
                "thumb_file": thumb_file,
                "clip_file": clip_file if seg_item["clip_url"] else None,
            })
        segments_out.append(seg_item)

    clean_windows = [{k: v for k, v in w.items() if not k.endswith("_frame")} for w in windows]
    out = {
        "source": source_name, "video_url": video_url, "model": active_name, "alt_model": alt_name,
        "duration": round(duration, 2), "fps": round(float(fps), 1), "threshold": thr,
        "max_prob": round(mx, 4), "mean_prob": round(float(np.mean(probs)), 4),
        "threat_ratio": round(float(np.mean(np.array(probs) >= thr)), 4),
        "verdict": verdict, "windows": clean_windows, "segments": segments_out,
    }
    if alt_name:
        out["alt_max_prob"] = round(max(alt_probs), 4)
        out["alt_verdict"] = "THREAT" if max(alt_probs) >= thr else "CLEAR"
    return out


def create_app(results_dir=None, db_path: Path = SOC_DB, auto_start_demo: bool = False) -> FastAPI:
    app = FastAPI(title="THREAT WATCH SOC")
    soc = SOCManager(results_dir=results_dir, db_path=db_path, auto_start_demo=auto_start_demo)
    live_sessions: dict[str, dict] = {}
    app.state.soc = soc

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
            "config": soc.get_config(),
            "stats": soc.store.stats(),
            "samples": [{"id": s["id"], "label": s["label"]} for s in _available_samples()],
        }

    # --- Çoklu Kamera Komuta Merkezi ---
    @app.get("/api/cameras")
    def api_cameras():
        return {"cameras": soc.list_cameras(), "stats": soc.store.stats()}

    @app.post("/api/cameras")
    def api_add_camera(body: CameraCreate):
        if not body.source.strip():
            raise HTTPException(status_code=400, detail="Kamera kaynağı (RTSP URL veya dosya) boş olamaz")
        return soc.add_camera(body.name, body.source, body.location)

    @app.post("/api/cameras/{cam_id}/toggle")
    def api_toggle_camera(cam_id: str):
        snap = soc.toggle_camera(cam_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Kamera bulunamadı")
        return snap

    @app.delete("/api/cameras/{cam_id}")
    def api_delete_camera(cam_id: str):
        if not soc.remove_camera(cam_id):
            raise HTTPException(status_code=404, detail="Kamera bulunamadı")
        return {"ok": True}

    @app.get("/api/cameras/{cam_id}/stream")
    def api_camera_stream(cam_id: str):
        worker = soc.cameras.get(cam_id)
        if not worker:
            raise HTTPException(status_code=404, detail="Kamera bulunamadı")

        def gen():
            while cam_id in soc.cameras:
                frame = worker.get_jpeg()
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                time.sleep(0.08)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    # --- Alarm Merkezi & Operatör Triyaj ---
    @app.get("/api/events")
    def api_events(status: str = Query(default="ALL"), camera_id: str = Query(default="ALL"), limit: int = 80):
        return {"events": soc.store.list_events(status=status, camera_id=camera_id, limit=limit),
                "stats": soc.store.stats()}

    @app.patch("/api/events/{ev_id}")
    def api_update_event(ev_id: str, body: EventUpdate):
        try:
            ev = soc.store.update_status(ev_id, body.status, body.note)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not ev:
            raise HTTPException(status_code=404, detail="Olay bulunamadı")
        if body.status == "CONFIRMED":
            wh = soc.store.get_setting("webhook_url", "")
            if wh:
                send_webhook_async(wh, {
                    "content": f"✅ **OPERATÖR ONAYLI ALARM** | `{ev['camera_name']}` | %{ev['prob']*100:.1f} | Güvenlik yönlendirildi.",
                    "event": ev,
                })
        return {"event": ev, "stats": soc.store.stats()}

    @app.delete("/api/events/{ev_id}")
    def api_delete_event(ev_id: str):
        if not soc.store.delete_event(ev_id):
            raise HTTPException(status_code=404, detail="Olay bulunamadı")
        return {"ok": True, "stats": soc.store.stats()}

    @app.delete("/api/events")
    def api_clear_events():
        soc.store.clear_all()
        return {"ok": True, "stats": soc.store.stats()}

    @app.get("/api/events/export")
    def api_export_events(fmt: str = Query(default="csv")):
        events = soc.store.list_events(limit=500)
        if fmt == "json":
            return JSONResponse(events, headers={"Content-Disposition": 'attachment; filename="soc_events.json"'})
        buf = io.StringIO()
        fields = ["id", "created_at", "camera_name", "mode", "status", "prob", "model", "time_range", "note"]
        w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(events)
        return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                 headers={"Content-Disposition": 'attachment; filename="soc_events.csv"'})

    # --- Ayarlar & Webhook ---
    @app.get("/api/config")
    def api_get_config():
        return soc.get_config()

    @app.post("/api/config")
    def api_set_config(body: ConfigUpdate):
        return soc.update_config(body.threshold, body.smooth, body.model, body.cooldown, body.webhook_url)

    @app.post("/api/webhook/test")
    def api_test_webhook():
        url = soc.store.get_setting("webhook_url", "")
        if not url or not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Geçerli bir Webhook URL (http/https) kaydedin")
        payload = {
            "content": "🔔 **THREAT WATCH SOC** — Test bildirimi başarılı.",
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=6) as resp:
                return {"ok": True, "status_code": resp.status}
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Webhook gönderilemedi: {e}")

    # --- Toplu Adli Tarama (Forensic NVR Batch Scanner) ---
    @app.post("/api/forensic/batch")
    async def api_forensic_batch(
        files: list[UploadFile] | None = File(default=None),
        use_demo_archive: bool = Form(default=False),
        threshold: float = Form(default=THRESHOLD),
        model: str = Form(default="auto"),
        n_windows: int = Form(default=10),
    ):
        targets = []
        if use_demo_archive:
            for folder, fname in [
                ("NonViolence", "NV_15.mp4"), ("Violence", "V_121.mp4"),
                ("NonViolence", "NV_23.mp4"), ("Violence", "V_117.mp4"),
                ("NonViolence", "NV_138.mp4"), ("Violence", "V_128.mp4"),
            ]:
                p = find_sample(folder, fname)
                if p:
                    targets.append((Path(p), fname, f"/api/media_raw/{folder}/{fname}"))
        elif files:
            for f in files[:20]:
                ext = Path(f.filename or "rec.mp4").suffix.lower() or ".mp4"
                fid = f"batch_{uuid.uuid4().hex[:8]}{ext}"
                vp = MEDIA_DIR / fid
                vp.write_bytes(await f.read())
                targets.append((vp, f.filename or fid, f"/api/media/{fid}"))
        else:
            raise HTTPException(status_code=400, detail="En az bir video seçin veya demo arşivi kullanın")

        results = []
        t0 = time.time()
        for vp, name, url in targets:
            try:
                res = _scan_single_video(vp, name, url, results_dir, model, threshold, n_windows,
                                         False, True, soc.store)
                results.append(res)
            except Exception as e:
                results.append({"source": name, "error": str(e), "verdict": "ERROR", "max_prob": 0.0, "segments": []})

        threats = [r for r in results if r.get("verdict") == "THREAT"]
        return {
            "scanned": len(results),
            "threats_found": len(threats),
            "elapsed_sec": round(time.time() - t0, 2),
            "results": results,
            "stats": soc.store.stats(),
        }

    # --- Medya, Örnekler ve Geriye Uyumlu Endpoint'ler ---
    @app.get("/api/media_raw/{folder}/{filename}")
    def api_media_raw(folder: str, filename: str):
        p = find_sample(folder, Path(filename).name)
        if not p:
            raise HTTPException(status_code=404, detail="Dosya bulunamadı")
        return FileResponse(p, media_type="video/mp4", filename=Path(p).name)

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
        return {"incidents": soc.store.list_events(limit=80)}

    @app.get("/api/incidents/{filename}")
    def api_incident_file(filename: str, download: int = Query(0)):
        safe = Path(filename).name
        p = INCIDENTS_DIR / safe
        if not p.exists():
            raise HTTPException(status_code=404, detail="Dosya bulunamadı")
        mt = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "video/mp4"
        headers = {"Content-Disposition": f'attachment; filename="{safe}"'} if download else None
        return FileResponse(str(p), media_type=mt, filename=safe, headers=headers)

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
            fid = f"vid_{uuid.uuid4().hex[:10]}{ext}"
            video_path = MEDIA_DIR / fid
            video_path.write_bytes(await file.read())
            video_url, source_name = f"/api/media/{fid}", file.filename or fid
        elif sample_id:
            video_path = _sample_path(sample_id)
            video_url, source_name = f"/api/sample/{sample_id}", video_path.name
        else:
            raise HTTPException(status_code=400, detail="Video dosyası veya örnek kimliği gerekli")
        try:
            return JSONResponse(_scan_single_video(
                video_path, source_name, video_url, results_dir, model, threshold,
                n_windows, compare, save_clips, soc.store,
            ))
        except NoCheckpoint as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Video çözülemedi: {e}")

    @app.post("/api/live/frame")
    async def api_live_frame(
        request: Request,
        session_id: str = Query(default="webcam"),
        source_label: str = Query(default="Canlı Kamera"),
        model: str = Query(default="auto"),
        threshold: float = Query(default=LIVE_DEFAULT_THR),
        smooth: int = Query(default=3),
        dual_check: bool = Query(default=True),
    ):
        raw = await request.body()
        if not raw:
            raise HTTPException(status_code=400, detail="Boş kare")
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=422, detail="Kare çözülemedi")

        m_name = None if model == "auto" else model
        try:
            with _GPU_LOCK:
                active_name, mdl = load(results_dir, model_name=m_name)
                alt_mdl = None
                if dual_check and model == "auto":
                    other = "baseline" if active_name == "gru" else "gru"
                    if find_checkpoint(results_dir, model_name=other)[1] is not None:
                        _, alt_mdl = load(results_dir, model_name=other)
        except NoCheckpoint as e:
            raise HTTPException(status_code=503, detail=str(e))

        st = live_sessions.setdefault(session_id, {
            "buf_rgb": [], "buf_bgr": [], "raw_hist": [], "last_event_t": 0.0, "streak": 0,
        })
        rgb_small = cv2.cvtColor(
            cv2.resize(bgr, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        st["buf_rgb"] = (st["buf_rgb"] + [rgb_small])[-N_FRAMES:]
        st["buf_bgr"] = (st["buf_bgr"] + [bgr])[-LIVE_CLIP_FRAMES:]
        n_buf = len(st["buf_rgb"])
        if n_buf < LIVE_MIN_FRAMES:
            return {"ready": False, "buffer": n_buf, "min_frames": LIVE_MIN_FRAMES,
                    "target_frames": N_FRAMES, "model": active_name}

        buf = st["buf_rgb"]
        clip = np.stack([buf[int(i)] for i in uniform_indices(len(buf), N_FRAMES)]) if len(buf) < N_FRAMES else np.stack(buf)

        # 1) Boş ekran (siyah/beyaz) ve hareketsiz sahne kapısı (Motion Gate)
        frame_std = float(clip.std())
        motion = float(np.abs(np.diff(np.stack(buf).astype(np.float32), axis=0)).mean())
        thr = float(threshold)
        if frame_std < MIN_STD or (thr > 0.0 and motion < MIN_MOTION):
            st["streak"] = 0
            st["raw_hist"] = (st["raw_hist"] + [0.0])[-60:]
            reason = "BOŞ EKRAN" if frame_std < MIN_STD else "HAREKET YOK"
            return {"ready": True, "prob": 0.0, "raw_prob": 0.0, "verdict": "CLEAR",
                    "gated": reason, "motion": round(motion, 2), "buffer": n_buf,
                    "target_frames": N_FRAMES, "model": active_name, "event": None}

        # 2) GPU çıkarımı + isteğe bağlı çift model (gru + baseline) doğrulaması
        with _GPU_LOCK:
            p_main = float(predict_clip(mdl, clip))
            if alt_mdl is not None:
                p_alt = float(predict_clip(alt_mdl, clip))
                p_raw = min(p_main, p_alt)  # iki modelin ikisi de şiddet demeli
            else:
                p_raw = p_main

        st["raw_hist"] = (st["raw_hist"] + [p_raw])[-60:]
        p = float(np.mean(st["raw_hist"][-max(1, min(int(smooth), 10)):]))

        # 3) Ardışık onay (tek karelik ani sıçramaları ele)
        if p >= thr:
            st["streak"] += 1
        else:
            st["streak"] = 0
        required = 1 if thr <= 0.0 else LIVE_CONFIRM_STREAK
        verdict = "THREAT" if (p >= thr and st["streak"] >= required) else "CLEAR"

        event = None
        now = time.time()
        if verdict == "THREAT" and (now - st["last_event_t"]) >= LIVE_COOLDOWN:
            st["last_event_t"] = now
            ev_id = f"cam_{uuid.uuid4().hex[:8]}"
            thumb_file, clip_file = f"{ev_id}.jpg", f"{ev_id}.mp4"
            save_thumb(bgr, INCIDENTS_DIR / thumb_file)
            saved_clip = save_clip_mp4(st["buf_bgr"], 4.0, INCIDENTS_DIR / clip_file)
            event = soc.store.add_event({
                "id": ev_id, "camera_id": session_id, "camera_name": source_label,
                "mode": "live", "status": "OPEN", "prob": round(p, 4), "model": active_name,
                "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "time_range": f"son {len(st['buf_bgr'])/4.0:.1f} sn",
                "thumb_file": thumb_file, "clip_file": clip_file if saved_clip else None,
            })

        return {"ready": True, "prob": round(p, 4), "raw_prob": round(p_raw, 4),
                "verdict": verdict, "gated": None, "motion": round(motion, 2),
                "streak": st["streak"], "buffer": n_buf, "target_frames": N_FRAMES,
                "model": active_name, "event": event}

    @app.post("/api/live/reset")
    def api_live_reset(session_id: str = Query(default="webcam")):
        live_sessions.pop(session_id, None)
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
