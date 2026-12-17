"""THREAT WATCH SOC Motoru:
- Çoklu kamera arka plan iş parçacıkları (RTSP/IP kamera, video/CCTV simülasyonu, tarayıcı webcam).
- Kalıcı SQLite olay veritabanı (OPEN / CONFIRMED / FALSE_ALARM / RESOLVED triyaj akışı).
- False Positive MLOps geri bildirim kaydı (data/feedback/false_positives/).
- İsteğe bağlı Webhook (Discord/Slack/HTTP JSON) alarm bildirimi.
"""
import datetime
import json
import shutil
import sqlite3
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from app import LIVE_MIN_FRAMES, THRESHOLD, find_sample, load, predict_clip
from common import CACHE_SIZE, DATA, N_FRAMES, RAW, uniform_indices

SOC_DB = DATA / "soc_events.db"
INCIDENTS_DIR = DATA / "incidents"
FEEDBACK_DIR = DATA / "feedback" / "false_positives"
INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

_GPU_LOCK = threading.Lock()


def save_clip_mp4(bgr_frames, fps, out_path: Path):
    if not bgr_frames:
        return False
    h, w = bgr_frames[0].shape[:2]
    fps = float(fps) if 1.0 <= (fps or 0) <= 60.0 else 10.0
    for fourcc_name in ("mp4v", "avc1"):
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


def save_thumb(bgr_frame, out_path: Path, max_w=400):
    h, w = bgr_frame.shape[:2]
    if w > max_w:
        bgr_frame = cv2.resize(bgr_frame, (max_w, max(1, int(h * max_w / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


# ----------------------------------------------------------------------------- SQLite Event Store
class EventStore:
    def __init__(self, db_path: Path = SOC_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self):
        c = sqlite3.connect(str(self.db_path), check_same_thread=False)
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self):
        with self._lock, self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    prob REAL NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    time_range TEXT,
                    thumb_file TEXT,
                    clip_file TEXT,
                    note TEXT DEFAULT ''
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)

    def add_event(self, ev: dict):
        with self._lock, self._conn() as c:
            c.execute(
                """INSERT INTO events
                   (id, camera_id, camera_name, mode, status, prob, model, created_at,
                    time_range, thumb_file, clip_file, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ev["id"], ev["camera_id"], ev["camera_name"], ev["mode"],
                    ev.get("status", "OPEN"), float(ev["prob"]), ev["model"],
                    ev["created_at"], ev.get("time_range", ""),
                    ev.get("thumb_file"), ev.get("clip_file"), ev.get("note", ""),
                ),
            )
        return self._format(ev)

    def _format(self, row: dict) -> dict:
        d = dict(row)
        d["thumb_url"] = f"/api/incidents/{d['thumb_file']}" if d.get("thumb_file") else None
        d["clip_url"] = f"/api/incidents/{d['clip_file']}" if d.get("clip_file") else None
        return d

    def list_events(self, status: str | None = None, camera_id: str | None = None, limit: int = 80):
        q = "SELECT * FROM events WHERE 1=1"
        args = []
        if status and status != "ALL":
            q += " AND status = ?"
            args.append(status)
        if camera_id and camera_id != "ALL":
            q += " AND camera_id = ?"
            args.append(camera_id)
        q += " ORDER BY created_at DESC LIMIT ?"
        args.append(int(limit))
        with self._lock, self._conn() as c:
            rows = c.execute(q, args).fetchall()
        return [self._format(dict(r)) for r in rows]

    def get_event(self, ev_id: str):
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM events WHERE id = ?", (ev_id,)).fetchone()
        return self._format(dict(row)) if row else None

    def update_status(self, ev_id: str, status: str, note: str | None = None):
        if status not in ("OPEN", "CONFIRMED", "FALSE_ALARM", "RESOLVED"):
            raise ValueError(f"Geçersiz durum: {status}")
        with self._lock, self._conn() as c:
            if note is not None:
                c.execute("UPDATE events SET status = ?, note = ? WHERE id = ?", (status, note, ev_id))
            else:
                c.execute("UPDATE events SET status = ? WHERE id = ?", (status, ev_id))
        ev = self.get_event(ev_id)
        # Human-in-the-Loop: Yanlış alarm işaretlenen kanıtları MLOps geri bildirim klasörüne kopyala
        if ev and status == "FALSE_ALARM":
            FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
            for key in ("thumb_file", "clip_file"):
                fn = ev.get(key)
                if fn and (INCIDENTS_DIR / fn).exists():
                    shutil.copy2(INCIDENTS_DIR / fn, FEEDBACK_DIR / fn)
            (FEEDBACK_DIR / f"{ev_id}.json").write_text(
                json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return ev

    def delete_event(self, ev_id: str):
        ev = self.get_event(ev_id)
        if not ev:
            return False
        for key in ("thumb_file", "clip_file"):
            if ev.get(key):
                (INCIDENTS_DIR / ev[key]).unlink(missing_ok=True)
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM events WHERE id = ?", (ev_id,))
        return True

    def clear_all(self):
        for ev in self.list_events(limit=1000):
            for key in ("thumb_file", "clip_file"):
                if ev.get(key):
                    (INCIDENTS_DIR / ev[key]).unlink(missing_ok=True)
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM events")
        return True

    def stats(self):
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) as n FROM events GROUP BY status").fetchall()
        counts = {r["status"]: r["n"] for r in rows}
        total = sum(counts.values())
        conf = counts.get("CONFIRMED", 0)
        fp = counts.get("FALSE_ALARM", 0)
        reviewed = conf + fp
        return {
            "total": total,
            "open": counts.get("OPEN", 0),
            "confirmed": conf,
            "false_alarm": fp,
            "resolved": counts.get("RESOLVED", 0),
            "operator_precision": round(conf / reviewed, 3) if reviewed else None,
            "feedback_samples": len(list(FEEDBACK_DIR.glob("*.json"))) if FEEDBACK_DIR.exists() else 0,
        }

    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str):
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))


def send_webhook_async(url: str, payload: dict):
    if not url or not url.startswith(("http://", "https://")):
        return
    def _post():
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass
    threading.Thread(target=_post, daemon=True).start()


# ----------------------------------------------------------------------------- Multi-Camera Worker
class CameraWorker:
    """Bağımsız kamera akış işleyicisi: RTSP/IP akışı veya demo CCTV video döngüsü."""

    def __init__(self, cam_id: str, name: str, sources: list[str], source_type: str,
                 manager: "SOCManager", location: str = ""):
        self.cam_id = cam_id
        self.name = name
        self.sources = [s for s in sources if s]
        self.source_type = source_type  # "sim" | "rtsp" | "file"
        self.location = location
        self.manager = manager

        self.running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.prob: float = 0.0
        self.verdict: str = "IDLE"
        self.fps: float = 0.0
        self.error: str | None = None
        self.alert_count: int = 0
        self.last_alert_at: str | None = None

        self._buf_rgb: list[np.ndarray] = []
        self._buf_bgr: list[np.ndarray] = []
        self._raw_hist: list[float] = []
        self._last_infer_t = 0.0
        self._last_alert_t = 0.0
        self._src_idx = 0

    def start(self):
        if self.running:
            return
        self.running = True
        self.error = None
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"cam-{self.cam_id}")
        self._thread.start()

    def stop(self):
        self.running = False
        self.verdict = "PAUSED"

    def snapshot(self) -> dict:
        return {
            "id": self.cam_id,
            "name": self.name,
            "location": self.location,
            "source_type": self.source_type,
            "source": self.sources[0] if self.source_type == "rtsp" else f"{len(self.sources)} klip döngüsü",
            "running": self.running,
            "prob": round(self.prob, 4),
            "verdict": self.verdict,
            "fps": round(self.fps, 1),
            "error": self.error,
            "alert_count": self.alert_count,
            "last_alert_at": self.last_alert_at,
            "stream_url": f"/api/cameras/{self.cam_id}/stream",
        }

    def get_jpeg(self) -> bytes:
        with self._lock:
            if self.latest_jpeg is not None:
                return self.latest_jpeg
        # Placeholder kare
        img = np.full((270, 480, 3), 12, dtype=np.uint8)
        msg = self.error or ("DURAKLATILDI" if not self.running else "BAĞLANIYOR...")
        cv2.putText(img, self.name, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (48, 194, 242), 2)
        cv2.putText(img, msg[:44], (18, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 180, 190), 1)
        _, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return enc.tobytes()

    def _open_next(self):
        if not self.sources:
            return None
        src = self.sources[self._src_idx % len(self.sources)]
        self._src_idx += 1
        cap = cv2.VideoCapture(src)
        return cap

    def _loop(self):
        cap = None
        frame_t0 = time.time()
        f_count = 0
        while self.running:
            if cap is None or not cap.isOpened():
                cap = self._open_next()
                if cap is None or not cap.isOpened():
                    self.error = "Akışa bağlanılamadı"
                    self.verdict = "OFFLINE"
                    time.sleep(1.5)
                    continue
                self.error = None

            ok, bgr = cap.read()
            if not ok:
                cap.release()
                cap = None
                if self.source_type == "rtsp":
                    time.sleep(0.5)
                continue

            # Gösterim boyutuna indir (480px genişlik -> düşük bant genişliği, akıcı MJPEG)
            h, w = bgr.shape[:2]
            if w > 480:
                bgr = cv2.resize(bgr, (480, max(1, int(h * 480 / w))), interpolation=cv2.INTER_AREA)

            f_count += 1
            now = time.time()
            if now - frame_t0 >= 1.0:
                self.fps = f_count / (now - frame_t0)
                f_count = 0
                frame_t0 = now

            # Her ~0.25 sn'de bir modele kare besle
            if now - self._last_infer_t >= 0.25:
                self._last_infer_t = now
                rgb_s = cv2.cvtColor(
                    cv2.resize(bgr, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                self._buf_rgb.append(rgb_s)
                self._buf_rgb = self._buf_rgb[-N_FRAMES:]
                self._buf_bgr.append(bgr.copy())
                self._buf_bgr = self._buf_bgr[-24:]
                if len(self._buf_rgb) >= LIVE_MIN_FRAMES:
                    self._run_inference(now, bgr)

            _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            with self._lock:
                self.latest_jpeg = enc.tobytes()

            # Simülasyon kliplerini gerçek zamanlı (~15 FPS) oynat
            if self.source_type != "rtsp":
                time.sleep(0.065)

        if cap is not None:
            cap.release()

    def _run_inference(self, now: float, bgr: np.ndarray):
        buf = self._buf_rgb
        clip = np.stack([buf[int(i)] for i in uniform_indices(len(buf), N_FRAMES)]) if len(buf) < N_FRAMES else np.stack(buf)
        if float(clip.std()) < 8.0 or float(np.abs(np.diff(np.stack(buf).astype(np.float32), axis=0)).mean()) < 3.0:
            self.prob = 0.0
            self.verdict = "CLEAR"
            return
        try:
            with _GPU_LOCK:
                model_name, mdl = load(self.manager.results_dir, model_name=self.manager.model_choice)
                p_raw = float(predict_clip(mdl, clip))
        except Exception as e:
            self.error = str(e)
            return

        self._raw_hist = (self._raw_hist + [p_raw])[-30:]
        sm = max(1, int(self.manager.smooth))
        self.prob = float(np.mean(self._raw_hist[-sm:]))
        thr = float(self.manager.threshold)
        self.verdict = "THREAT" if self.prob >= thr else "CLEAR"

        if self.verdict == "THREAT" and (now - self._last_alert_t) >= self.manager.cooldown:
            self._last_alert_t = now
            self.alert_count += 1
            ts_iso = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.last_alert_at = ts_iso.split(" ")[1]
            ev_id = f"soc_{uuid.uuid4().hex[:8]}"
            thumb_file = f"{ev_id}.jpg"
            clip_file = f"{ev_id}.mp4"
            save_thumb(bgr, INCIDENTS_DIR / thumb_file)
            saved_clip = save_clip_mp4(list(self._buf_bgr), 8.0, INCIDENTS_DIR / clip_file)
            ev = self.manager.store.add_event({
                "id": ev_id,
                "camera_id": self.cam_id,
                "camera_name": self.name,
                "mode": self.source_type,
                "status": "OPEN",
                "prob": round(self.prob, 4),
                "model": model_name,
                "created_at": ts_iso,
                "time_range": f"son {len(self._buf_bgr)/8.0:.1f} sn",
                "thumb_file": thumb_file,
                "clip_file": clip_file if saved_clip else None,
            })
            wh = self.manager.store.get_setting("webhook_url", "")
            if wh:
                send_webhook_async(wh, {
                    "content": f"🚨 **THREAT WATCH ALARM** | `{self.name}` | P(tehdit): %{self.prob*100:.1f} | {ts_iso}",
                    "event": ev,
                })


# ----------------------------------------------------------------------------- SOC Manager
class SOCManager:
    def __init__(self, results_dir=None, db_path: Path = SOC_DB, auto_start_demo: bool = False):
        self.results_dir = results_dir
        self.store = EventStore(db_path)
        self.threshold = float(self.store.get_setting("threshold", str(THRESHOLD)))
        self.smooth = int(self.store.get_setting("smooth", "3"))
        self.cooldown = float(self.store.get_setting("cooldown", "8.0"))
        mc = self.store.get_setting("model", "auto")
        self.model_choice = None if mc == "auto" else mc
        self.cameras: dict[str, CameraWorker] = {}
        if auto_start_demo:
            self._init_demo_cameras()

    def _find_demo_playlist(self, items: list[tuple[str, str]]) -> list[str]:
        out = []
        for folder, fname in items:
            p = find_sample(folder, fname)
            if p:
                out.append(p)
        return out

    def _init_demo_cameras(self):
        # 3 gerçekçi simüle CCTV kanalı (4. slot kullanıcı webcam / RTSP için ayrılır)
        c1 = self._find_demo_playlist([("NonViolence", "NV_15.mp4"), ("Violence", "V_121.mp4"), ("NonViolence", "NV_23.mp4")])
        c2 = self._find_demo_playlist([("NonViolence", "NV_23.mp4"), ("NonViolence", "NV_15.mp4")])
        c3 = self._find_demo_playlist([("NonViolence", "NV_138.mp4"), ("Violence", "V_117.mp4"), ("NonViolence", "NV_15.mp4")])
        presets = [
            ("cam-01", "CAM-01 · ANA GİRİŞ", "Kat 0 · Dış Kapı", c1),
            ("cam-02", "CAM-02 · KORİDOR B", "Kat 1 · Doğu Kanat", c2),
            ("cam-03", "CAM-03 · OTOPARK", "B1 · Araç Girişi", c3),
        ]
        for cid, name, loc, srcs in presets:
            if srcs:
                w = CameraWorker(cid, name, srcs, "sim", self, location=loc)
                self.cameras[cid] = w
                w.start()

    def add_camera(self, name: str, source: str, location: str = "") -> dict:
        cid = f"cam-{uuid.uuid4().hex[:6]}"
        stype = "rtsp" if source.lower().startswith(("rtsp://", "http://", "https://")) else "file"
        w = CameraWorker(cid, name.strip() or cid.upper(), [source.strip()], stype, self, location=location)
        self.cameras[cid] = w
        w.start()
        return w.snapshot()

    def remove_camera(self, cam_id: str) -> bool:
        w = self.cameras.pop(cam_id, None)
        if not w:
            return False
        w.stop()
        return True

    def toggle_camera(self, cam_id: str):
        w = self.cameras.get(cam_id)
        if not w:
            return None
        if w.running:
            w.stop()
        else:
            w.start()
        return w.snapshot()

    def update_config(self, threshold=None, smooth=None, model=None, cooldown=None, webhook_url=None):
        if threshold is not None:
            self.threshold = float(threshold)
            self.store.set_setting("threshold", str(self.threshold))
        if smooth is not None:
            self.smooth = max(1, int(smooth))
            self.store.set_setting("smooth", str(self.smooth))
        if cooldown is not None:
            self.cooldown = max(2.0, float(cooldown))
            self.store.set_setting("cooldown", str(self.cooldown))
        if model is not None:
            self.model_choice = None if model == "auto" else model
            self.store.set_setting("model", model)
        if webhook_url is not None:
            self.store.set_setting("webhook_url", webhook_url.strip())
        return self.get_config()

    def get_config(self) -> dict:
        return {
            "threshold": self.threshold,
            "smooth": self.smooth,
            "cooldown": self.cooldown,
            "model": self.model_choice or "auto",
            "webhook_url": self.store.get_setting("webhook_url", ""),
        }

    def list_cameras(self) -> list[dict]:
        return [w.snapshot() for w in self.cameras.values()]

    def shutdown(self):
        for w in self.cameras.values():
            w.stop()
