"""THREAT WATCH — Gözetim HUD arayüzü (Gradio).
- VİDEO ANALİZİ: dosya/webcam -> pencere bazında analiz, tehdit anları galerisi, gru/baseline karşılaştırma, JSON rapor.
- CANLI İZLEME: 4. kareden itibaren hızlı tahmin, yumuşatma, tehdit anında otomatik olay/kare kaydı.
Özgün tema; herhangi bir dizinin/filmin logosu, adı ya da görseli kullanılmaz."""
import datetime
import html as _html
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import (RESULTS, RAW, DATA, CACHE_SIZE, N_FRAMES, prepare, read_all_frames,
                    sample_window, uniform_indices)
from models import build

MODEL_PREF = ["gru", "baseline"]
THRESHOLD = 0.5
MAX_WINDOWS = 16
LIVE_HISTORY = 90
LIVE_MIN_FRAMES = 4                # ~1.2 sn'de ilk tahmin (16 kare beklenmez)
LIVE_STREAM_EVERY = 0.3
LIVE_EVENT_COOLDOWN = 2.0          # aynı olay için arka arkaya tekrar kayıt engeli (sn)
_cache = {}


class NoCheckpoint(RuntimeError):
    pass


# ----------------------------------------------------------------------------- model
def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def find_checkpoint(results_dir=None, model_name=None):
    results_dir = RESULTS if results_dir is None else results_dir
    order = [model_name] if model_name in MODEL_PREF else MODEL_PREF
    for m in order:
        p = Path(results_dir) / m / "best.pt"
        if p.exists():
            return m, p
    return None, None


def load(results_dir=None, model_name=None):
    name, p = find_checkpoint(results_dir, model_name=model_name)
    if p is None:
        raise NoCheckpoint("Eğitilmiş model bulunamadı (results/<model>/best.pt). "
                           "Önce src/train.py çalıştırın; rastgele tahmin üretilmez.")
    device = device_name()
    key = f"{p}:{device}"
    if key not in _cache:
        ck = torch.load(p, map_location=device)
        m = build(name, pretrained=False); m.load_state_dict(ck["model"])
        _cache[key] = (name, m.to(device).eval())
    return _cache[key]


@torch.no_grad()
def predict_clip(model, clip_u8):
    """(16,128,128,3) uint8 RGB -> P(threat)."""
    device = next(model.parameters()).device
    return torch.softmax(model(prepare(clip_u8, device=device)), 1)[0, 1].item()


def load_metrics(results_dir=None):
    p = Path(RESULTS if results_dir is None else results_dir) / "metrics.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _thumb_rgb(bgr_frame, max_w=320):
    h, w = bgr_frame.shape[:2]
    if w > max_w:
        scale = max_w / w
        bgr_frame = cv2.resize(bgr_frame, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- video analizi
@torch.no_grad()
def analyze(video_path, results_dir=None, n_windows=MAX_WINDOWS, loader=read_all_frames,
            threshold=THRESHOLD, model_name=None, compare=False):
    """Videoyu BİR KEZ sıralı çözer (webm/mp4 aynı yol, seek yok), sonra pencereleri bellekten kurar.
    compare=True ise hem gru hem baseline (varsa) aynı pencerelerde çalıştırılır."""
    name, model = load(results_dir, model_name=model_name)
    alt_name, alt_model = None, None
    if compare:
        other = "baseline" if name == "gru" else "gru"
        _, p_alt = find_checkpoint(results_dir, model_name=other)
        if p_alt is not None:
            alt_name, alt_model = load(results_dir, model_name=other)

    frames, meta = loader(video_path)
    if not frames:
        raise ValueError("videodan kare okunamadı")
    kept = len(frames)
    fps = meta.get("fps") or 30.0
    step = meta.get("step", 1) or 1
    duration = meta.get("duration") or (meta.get("frames", kept * step) / fps)
    n_windows = max(1, min(int(n_windows), kept // N_FRAMES or 1))
    edges = np.linspace(0, kept, n_windows + 1).astype(int)

    probs, alt_probs, times, thumbs = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        b = max(int(b), int(a) + 1)
        clip = sample_window(frames, int(a), b)
        p = predict_clip(model, clip)
        probs.append(p)
        if alt_model is not None:
            alt_probs.append(predict_clip(alt_model, clip))
        t_mid = float((a + b) / 2 * step / fps)
        times.append(t_mid)
        mid_idx = min(kept - 1, (int(a) + b) // 2)
        thumbs.append(_thumb_rgb(frames[mid_idx]))

    mx = max(probs)
    res = dict(model=name, times=times, probs=probs, max_prob=mx, mean_prob=float(np.mean(probs)),
               verdict="THREAT" if mx >= threshold else "CLEAR", duration=float(duration),
               threshold=float(threshold),
               threat_ratio=float(np.mean(np.array(probs) >= threshold)),
               thumbs=thumbs)
    if alt_model is not None:
        res["alt_model"] = alt_name
        res["alt_probs"] = alt_probs
        res["alt_max_prob"] = max(alt_probs)
        res["alt_verdict"] = "THREAT" if max(alt_probs) >= threshold else "CLEAR"
    return res


def keyframe_gallery(res, max_items=6):
    """Eşiği aşan pencerelerin (yoksa en yüksek riskli 4 pencerenin) karelerini döndürür."""
    thr = res.get("threshold", THRESHOLD)
    thumbs = res.get("thumbs") or []
    if not thumbs:
        return []
    indexed = list(enumerate(zip(res["times"], res["probs"], thumbs)))
    hot = [x for x in indexed if x[1][1] >= thr]
    chosen = sorted(hot, key=lambda x: x[1][1], reverse=True)[:max_items] if hot else \
             sorted(indexed, key=lambda x: x[1][1], reverse=True)[:min(4, len(indexed))]
    chosen.sort(key=lambda x: x[0])  # zaman sırasına diz
    return [(img, f"{t:.1f}s · %{p*100:.1f} {'THREAT' if p >= thr else 'CLEAR'}")
            for _, (t, p, img) in chosen]


def write_report_json(res, video_path):
    """Analiz sonucunu indirilebilir JSON dosyasına yazar (görsel dizileri hariç)."""
    payload = {k: v for k, v in res.items() if k != "thumbs"}
    payload["source"] = Path(str(video_path)).name
    payload["analyzed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    out = Path(tempfile.gettempdir()) / f"threat_watch_report_{int(time.time())}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(out)


def timeline_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    thr = res.get("threshold", THRESHOLD)
    bg = "#0b1014"
    fig, ax = plt.subplots(figsize=(7.2, 2.7), facecolor=bg)
    ax.set_facecolor(bg)
    t, p = np.array(res["times"]), np.array(res["probs"])
    ax.fill_between(t, 0, p, color="#f2c230", alpha=0.10)
    ax.fill_between(t, thr, p, where=p >= thr, color="#ff3b30", alpha=0.45, interpolate=True)
    ax.plot(t, p, color="#f2c230", lw=1.9, marker="o", ms=3.5, mfc="#0b1014", mec="#f2c230",
            label=res["model"])
    if res.get("alt_probs"):
        ax.plot(t, np.array(res["alt_probs"]), color="#38bdf8", lw=1.5, ls="-.", marker="s", ms=3,
                label=res["alt_model"])
    ax.axhline(thr, color="#ff3b30", ls="--", lw=1.0, label=f"eşik ({thr:.2f})")
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("zaman (sn)", color="#7f949c"); ax.set_ylabel("P(tehdit)", color="#7f949c")
    ax.tick_params(colors="#7f949c", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#1f2c33")
    ax.grid(color="#16222a", lw=0.6)
    leg = ax.legend(loc="upper right", frameon=True, facecolor="#0b1014", edgecolor="#1f2c33", fontsize=8)
    for txt in leg.get_texts():
        txt.set_color("#d3e0e4")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- HUD html
def _gauge(p, thr):
    p = float(np.clip(p, 0, 1))
    cls = "hot" if p >= thr else "cool"
    return (f'<div class="gauge"><div class="gauge-fill {cls}" style="width:{p*100:.1f}%"></div>'
            f'<div class="gauge-mark" style="left:{thr*100:.1f}%"></div></div>')


def _stat(label, value):
    return f'<div class="stat"><span>{label}</span><b>{value}</b></div>'


def hud_html(res=None, msg=None):
    if msg:
        return (f'<div class="hud-card warn"><div class="hud-tag">[ SİSTEM ]</div>'
                f'<div class="hud-msg">{_html.escape(str(msg))}</div></div>')
    if res is None:
        return ('<div class="hud-card idle"><div class="hud-tag">[ STANDBY ]</div>'
                '<div class="hud-big">AWAITING FEED</div>'
                '<div class="hud-sub">Video yükleyin, webcam ile kaydedin ya da aşağıdaki örneklerden birine tıklayın.</div></div>')
    thr = res.get("threshold", THRESHOLD)
    cls = "threat" if res["verdict"] == "THREAT" else "clear"
    stats = [
        _stat("tepe", f'{res["max_prob"]*100:.1f}%'),
        _stat("ortalama", f'{res["mean_prob"]*100:.1f}%'),
        _stat("tehdit oranı", f'{res.get("threat_ratio", 0)*100:.0f}%'),
        _stat("pencere", f'{len(res["probs"])}'),
        _stat("süre", f'{res["duration"]:.1f} sn'),
        _stat("model", res["model"]),
    ]
    cmp_line = ""
    if res.get("alt_model"):
        cmp_line = (f'<div class="cmp-bar">KARŞILAŞTIRMA · <b>{res["alt_model"]}</b>: '
                    f'{res["alt_verdict"]} (tepe {res["alt_max_prob"]*100:.1f}%)</div>')
    return (f'<div class="hud-card {cls}"><div class="hud-tag">[ ASSESSMENT ]'
            f'<span class="thr">eşik {thr*100:.0f}%</span></div>'
            f'<div class="hud-big">{res["verdict"]}</div>{_gauge(res["max_prob"], thr)}'
            f'<div class="stats">{"".join(stats)}</div>{cmp_line}</div>')


def run(video, threshold=THRESHOLD, model_choice="auto", n_windows=MAX_WINDOWS):
    if video is None:
        return hud_html(msg="Video yüklenmedi."), None, [], [], None
    compare = (model_choice == "karşılaştır (gru vs baseline)")
    m_name = None if (model_choice == "auto" or compare) else model_choice
    try:
        res = analyze(video, threshold=float(threshold), model_name=m_name,
                      n_windows=int(n_windows), compare=compare)
    except NoCheckpoint as e:
        return hud_html(msg=f"MODEL YOK: {e}"), None, [], [], None
    except Exception as e:
        return hud_html(msg=f"Analiz hatası: {e}"), None, [], [], None
    thr = res["threshold"]
    if res.get("alt_probs"):
        rows = [[f"{t:.1f}", f"{p*100:.1f}%", f"{ap*100:.1f}%", "THREAT" if p >= thr else "-"]
                for t, p, ap in zip(res["times"], res["probs"], res["alt_probs"])]
    else:
        rows = [[f"{t:.1f}", f"{p*100:.1f}%", "-", "THREAT" if p >= thr else "-"]
                for t, p in zip(res["times"], res["probs"])]
    gal = keyframe_gallery(res)
    rpt = write_report_json(res, video)
    return hud_html(res), timeline_figure(res), gal, rows, rpt


# ----------------------------------------------------------------------------- canlı izleme
def new_live_state():
    return {"buf": [], "hist": [], "raw_hist": [], "t0": None, "n": 0,
            "events": [], "event_imgs": [], "last_event_t": 0.0}


def history_svg(hist, thr, w=640, h=140):
    pad = 6
    y_thr = pad + (1 - thr) * (h - 2 * pad)
    parts = [f'<svg class="live-svg" viewBox="0 0 {w} {h}" preserveAspectRatio="none">',
             f'<line x1="0" x2="{w}" y1="{y_thr:.1f}" y2="{y_thr:.1f}" class="thr-line"/>']
    if len(hist) >= 2:
        n = LIVE_HISTORY - 1
        pts = [(w - (len(hist) - 1 - i) * w / n, pad + (1 - p) * (h - 2 * pad)) for i, p in enumerate(hist)]
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        area = f"{pts[0][0]:.1f},{h} " + line + f" {pts[-1][0]:.1f},{h}"
        parts.append(f'<polygon points="{area}" class="area"/>')
        parts.append(f'<polyline points="{line}" class="line"/>')
        x, y = pts[-1]
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" class="{"dot-hot" if hist[-1] >= thr else "dot"}"/>')
    parts.append("</svg>")
    return '<div class="live-chart"><div class="hud-tag">[ CANLI P(tehdit) ]</div>' + "".join(parts) + "</div>"


def live_hud(state, thr, model=None, msg=None, sound=False):
    if msg:
        return hud_html(msg=msg)
    n_buf = len(state["buf"])
    if not state["hist"]:
        return ('<div class="hud-card idle"><div class="hud-tag">[ CANLI ]</div>'
                f'<div class="hud-big">HAZIRLANIYOR {n_buf}/{LIVE_MIN_FRAMES}</div>'
                '<div class="hud-sub">Kamerayı açın; ~1.2 sn içinde anlık tehdit takibi başlar.</div></div>')
    p = state["hist"][-1]
    cls = "threat" if p >= thr else "clear"
    label = "THREAT" if cls == "threat" else "CLEAR"
    elapsed = time.time() - state["t0"] if state["t0"] else 0.0
    mode_tag = "CANLI" if n_buf >= N_FRAMES else f"ISINMA {n_buf}/{N_FRAMES}"
    stats = "".join([
        _stat("anlık", f"{p*100:.1f}%"),
        _stat("tepe", f"{max(state['hist'])*100:.1f}%"),
        _stat("olay", f"{len(state['events'])}"),
        _stat("tampon", f"{n_buf}/{N_FRAMES}"),
        _stat("süre", f"{elapsed:.0f} sn"),
        _stat("model", model or "-"),
    ])
    beep = ('<img src="x" style="display:none" onerror="try{var a=new AudioContext(),o=a.createOscillator(),'
            'g=a.createGain();o.frequency.value=880;g.gain.value=0.08;o.connect(g);g.connect(a.destination);'
            'o.start();setTimeout(()=>{o.stop();a.close()},140)}catch(e){}">'
            if (sound and cls == "threat") else "")
    return (f'<div class="hud-card {cls} live"><div class="hud-tag">[ {mode_tag} ]<span class="rec">● REC</span>'
            f'<span class="thr">eşik {thr*100:.0f}%</span></div>'
            f'<div class="hud-big">{label}</div>{_gauge(p, thr)}<div class="stats">{stats}</div>{beep}</div>')


@torch.no_grad()
def live_step(frame, state, threshold=THRESHOLD, model_choice="auto", smooth=3, sound=False, results_dir=None):
    """Webcam'den gelen tek RGB kare -> (hud_html, grafik_html, olay_galerisi, olay_tablosu, state).
    LIVE_MIN_FRAMES (4) kareden itibaren mevcut tamponu 16'ya örnekleyerek hemen tahmin verir."""
    state = state if isinstance(state, dict) and "buf" in state else new_live_state()
    thr = float(threshold)
    smooth = max(1, int(smooth))
    if frame is None:
        return live_hud(state, thr), history_svg(state["hist"], thr), state["event_imgs"], state["events"], state
    fr = np.asarray(frame)
    if fr.ndim == 2:
        fr = np.stack([fr] * 3, -1)
    fr = fr[..., :3].astype(np.uint8)
    state["buf"].append(cv2.resize(fr, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA))
    state["buf"] = state["buf"][-N_FRAMES:]
    state["n"] += 1
    if state["t0"] is None:
        state["t0"] = time.time()
    m_name = None if model_choice == "auto" else model_choice
    try:
        name, model = load(results_dir, model_name=m_name)
    except NoCheckpoint as e:
        return live_hud(state, thr, msg=f"MODEL YOK: {e}"), history_svg(state["hist"], thr), \
               state["event_imgs"], state["events"], state
    if len(state["buf"]) < LIVE_MIN_FRAMES:
        return live_hud(state, thr, name), history_svg(state["hist"], thr), \
               state["event_imgs"], state["events"], state

    buf = state["buf"]
    if len(buf) < N_FRAMES:
        idx = uniform_indices(len(buf), N_FRAMES)
        clip = np.stack([buf[int(i)] for i in idx])
    else:
        clip = np.stack(buf)
    p_raw = predict_clip(model, clip)
    state["raw_hist"] = (state["raw_hist"] + [p_raw])[-LIVE_HISTORY:]
    p = float(np.mean(state["raw_hist"][-smooth:]))
    state["hist"] = (state["hist"] + [p])[-LIVE_HISTORY:]

    now = time.time()
    if p >= thr and (now - state["last_event_t"]) >= LIVE_EVENT_COOLDOWN:
        state["last_event_t"] = now
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        state["events"] = ([[ts, f"{p*100:.1f}%", name]] + state["events"])[:20]
        snap = cv2.resize(fr, (320, max(1, int(320 * fr.shape[0] / max(1, fr.shape[1])))),
                          interpolation=cv2.INTER_AREA)
        state["event_imgs"] = ([(snap, f"{ts} · %{p*100:.1f} THREAT")] + state["event_imgs"])[:12]

    return live_hud(state, thr, name, sound=bool(sound)), history_svg(state["hist"], thr), \
           state["event_imgs"], state["events"], state


def live_reset():
    st = new_live_state()
    return live_hud(st, THRESHOLD), history_svg([], THRESHOLD), [], [], st


# ----------------------------------------------------------------------------- arayüz
def header_html(results_dir=None):
    name, _ = find_checkpoint(results_dir)
    m = load_metrics(results_dir)
    dev = device_name().upper()
    badges = [f'<span class="badge">MODEL · {name or "YOK"}</span>', f'<span class="badge">CİHAZ · {dev}</span>']
    if name and name in m:
        badges.append(f'<span class="badge ok">TEST ACC · {m[name]["accuracy"]*100:.1f}%</span>')
        if m[name].get("roc_auc"):
            badges.append(f'<span class="badge ok">AUC · {m[name]["roc_auc"]:.3f}</span>')
    return ('<div class="hud-header"><div><div class="hud-title">// THREAT WATCH</div>'
            '<div class="hud-subtitle">VIDEO ANALYSIS · MobileNetV3 + BiGRU · şiddet tespiti</div></div>'
            f'<div class="badges">{"".join(badges)}</div></div>')


def about_md(results_dir=None):
    m = load_metrics(results_dir)
    rows = ["| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |", "|---|---|---|---|---|---|"]
    for k in MODEL_PREF[::-1]:
        if k in m:
            r = m[k]
            rows.append(f"| `{k}` | {r['accuracy']*100:.1f}% | {r['precision']*100:.1f}% | "
                        f"{r['recall']*100:.1f}% | {r['f1']*100:.1f}% | {r.get('roc_auc') or 0:.4f} |")
    table = "\n".join(rows) if len(rows) > 2 else "_metrics.json bulunamadı._"
    return f"""
### Nasıl çalışır?
- **Video Analizi:** Yüklenen veya webcam'den kaydedilen video (`.mp4`, `.avi`, `.webm`) tek geçişte sıralı çözülür, seçilen pencere sayısına bölünür. Her pencereden {N_FRAMES} kare alınır ve tehdit anlarının kareleri zaman damgasıyla galeriye eklenir. İsterseniz `karşılaştır (gru vs baseline)` seçip iki modeli aynı grafikte görebilir ve JSON rapor indirebilirsiniz.
- **Canlı İzleme:** Webcam akışında ~{LIVE_MIN_FRAMES * LIVE_STREAM_EVERY:.1f} sn içinde tahmin başlar; hareketli ortalama yumuşatma ile yanlış alarmlar azaltılır ve eşik aşıldığında o anın karesi otomatik olarak **Olay Geçmişi**'ne kaydedilir.

### Test kümesi sonuçları (n = 300)
{table}

> Not: Model 2000 kısa (≈5 sn) klip üzerinde eğitildi; kalabalık ve temaslı spor sahnelerinde yanlış alarm verebilir.
"""


CSS = """
:root, .dark { --hud-bg:#05080a; --hud-panel:#0b1014; --hud-line:#1f2c33; --hud-dim:#7f949c;
  --hud-text:#d3e0e4; --hud-amber:#f2c230; --hud-red:#ff3b30; --hud-green:#3ddc84; }
body, .gradio-container { background:radial-gradient(1200px 600px at 10% -10%, #10202a 0%, var(--hud-bg) 55%) !important;
  color:var(--hud-text) !important; font-family:'JetBrains Mono','Consolas','Courier New',monospace !important; }
.gradio-container { max-width:1320px !important; padding-top:8px !important; }
.hud-header { display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap;
  border-bottom:1px solid var(--hud-line); padding:2px 2px 10px; margin-bottom:2px; }
.hud-title { font-size:1.7em; letter-spacing:.35em; color:var(--hud-amber); text-shadow:0 0 18px rgba(242,194,48,.25); }
.hud-subtitle { color:var(--hud-dim); font-size:.76em; letter-spacing:.16em; margin-top:2px; }
.badges { display:flex; gap:8px; flex-wrap:wrap; }
.badge { border:1px solid var(--hud-line); background:var(--hud-panel); color:var(--hud-dim); padding:3px 9px;
  font-size:.7em; letter-spacing:.14em; border-radius:2px; }
.badge.ok { color:var(--hud-green); border-color:rgba(61,220,132,.35); }
.hud-card { border:1px solid var(--hud-line); padding:14px 16px; background:linear-gradient(180deg,#0d141a,#090d11);
  position:relative; border-radius:3px; min-height:158px; }
.hud-card::before, .hud-card::after { content:''; position:absolute; width:14px; height:14px; }
.hud-card::before { top:-1px; left:-1px; border-top:2px solid var(--hud-amber); border-left:2px solid var(--hud-amber); }
.hud-card::after { bottom:-1px; right:-1px; border-bottom:2px solid var(--hud-amber); border-right:2px solid var(--hud-amber); }
.hud-tag { color:var(--hud-dim); font-size:.7em; letter-spacing:.22em; display:flex; gap:12px; align-items:center; }
.hud-tag .thr { margin-left:auto; } .hud-tag .rec { color:var(--hud-red); animation:blink 1.2s infinite; }
.hud-big { font-size:2.1em; letter-spacing:.3em; margin:6px 0 8px; color:var(--hud-text); }
.hud-sub, .hud-msg { color:var(--hud-dim); font-size:.86em; }
.hud-card.threat { border-color:rgba(255,59,48,.75); box-shadow:0 0 0 1px rgba(255,59,48,.15), 0 0 28px rgba(255,59,48,.18) inset; }
.hud-card.threat .hud-big { color:var(--hud-red); text-shadow:0 0 16px rgba(255,59,48,.45); }
.hud-card.threat::before, .hud-card.threat::after { border-color:var(--hud-red); }
.hud-card.clear .hud-big { color:var(--hud-green); text-shadow:0 0 14px rgba(61,220,132,.3); }
.hud-card.warn { border-color:var(--hud-amber); } .hud-card.warn .hud-msg { color:var(--hud-amber); }
.hud-card.idle .hud-big { color:var(--hud-amber); font-size:1.5em; }
.gauge { position:relative; height:9px; background:#141d23; border:1px solid var(--hud-line); border-radius:2px; overflow:hidden; }
.gauge-fill { height:100%; transition:width .25s ease; }
.gauge-fill.cool { background:linear-gradient(90deg,#1e6f4c,var(--hud-green)); }
.gauge-fill.hot { background:linear-gradient(90deg,#b8860b,var(--hud-red)); }
.gauge-mark { position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--hud-amber); }
.stats { display:grid; grid-template-columns:repeat(3,1fr); gap:6px 12px; margin-top:12px; }
.stat { display:flex; flex-direction:column; border-left:2px solid var(--hud-line); padding-left:8px; }
.stat span { color:var(--hud-dim); font-size:.66em; letter-spacing:.15em; text-transform:uppercase; }
.stat b { font-weight:600; font-size:.98em; }
.cmp-bar { margin-top:10px; padding-top:8px; border-top:1px dashed var(--hud-line); color:#38bdf8; font-size:.82em; }
.live-chart { border:1px solid var(--hud-line); background:var(--hud-panel); padding:10px 12px; border-radius:3px; }
.live-svg { width:100%; height:140px; display:block; margin-top:6px; }
.live-svg .line { fill:none; stroke:var(--hud-amber); stroke-width:2; vector-effect:non-scaling-stroke; }
.live-svg .area { fill:rgba(242,194,48,.10); }
.live-svg .thr-line { stroke:var(--hud-red); stroke-dasharray:6 5; stroke-width:1; vector-effect:non-scaling-stroke; }
.live-svg .dot { fill:var(--hud-green); } .live-svg .dot-hot { fill:var(--hud-red); }
#analyze-btn { letter-spacing:.28em; font-weight:700; min-height:46px; }
.tab-nav button, button[role=tab] { letter-spacing:.16em !important; }
@keyframes blink { 50% { opacity:.25; } }
@media (max-width:700px){ .hud-title{font-size:1.25em;} .hud-big{font-size:1.5em;} .stats{grid-template-columns:repeat(2,1fr);} }
"""

FORCE_DARK_JS = """() => { document.body.classList.add('dark'); document.documentElement.classList.add('dark'); }"""


def make_theme():
    import gradio as gr
    return gr.themes.Base(primary_hue="amber", secondary_hue="red", neutral_hue="slate",
                          font=["JetBrains Mono", "Consolas", "monospace"],
                          font_mono=["JetBrains Mono", "Consolas", "monospace"]).set(
        body_background_fill="#05080a", body_background_fill_dark="#05080a",
        block_background_fill="#0b1014", block_background_fill_dark="#0b1014",
        block_border_color="#1f2c33", block_border_color_dark="#1f2c33",
        block_label_background_fill_dark="#0b1014", block_title_text_color_dark="#7f949c",
        body_text_color_dark="#d3e0e4", input_background_fill_dark="#0f171c",
        button_primary_background_fill="#f2c230", button_primary_background_fill_dark="#f2c230",
        button_primary_background_fill_hover_dark="#ffd54a", button_primary_text_color_dark="#05080a",
        button_primary_text_color="#05080a", slider_color_dark="#f2c230", slider_color="#f2c230",
    )


def find_sample(folder, filename):
    if not RAW.exists():
        return None
    hits = [h for h in sorted(RAW.rglob(filename)) if h.parent.name == folder]
    return str(hits[0]) if hits else None


def build_ui():
    import gradio as gr
    sample_v = find_sample("Violence", "V_121.mp4")
    sample_nv = find_sample("NonViolence", "NV_15.mp4") or find_sample("NonViolence", "NV_120.mp4")

    with gr.Blocks(title="THREAT WATCH") as demo:
        gr.HTML(header_html())
        with gr.Tabs():
            with gr.Tab("VİDEO ANALİZİ"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        vid = gr.Video(label="FEED INPUT — yükle ya da webcam ile kaydet",
                                       sources=["upload", "webcam"], height=260)
                        btn = gr.Button("ANALİZ ET", variant="primary", elem_id="analyze-btn")
                        if sample_v or sample_nv:
                            with gr.Row():
                                ex_v_btn = gr.Button("▶ Şiddet Örneği (V_121)", size="sm",
                                                     visible=bool(sample_v))
                                ex_nv_btn = gr.Button("▶ Normal Örnek (NV_15)", size="sm",
                                                      visible=bool(sample_nv))
                        with gr.Accordion("AYARLAR (Model · Eşik · Hassasiyet)", open=False):
                            model_sel = gr.Radio(
                                ["auto", "gru", "baseline", "karşılaştır (gru vs baseline)"],
                                value="auto", label="MODEL",
                            )
                            with gr.Row():
                                thr_sl = gr.Slider(0.1, 0.9, value=THRESHOLD, step=0.05, label="EŞİK")
                                win_sl = gr.Slider(4, 24, value=MAX_WINDOWS, step=4, label="PENCERE SAYISI")
                        rpt_file = gr.File(label="ANALİZ RAPORU (JSON)", interactive=False)
                    with gr.Column(scale=6):
                        verdict = gr.HTML(hud_html())
                        plot = gr.Plot(label="THREAT TIMELINE")
                        gal = gr.Gallery(label="TEHDİT ANLARI / KRİTİK KARELER", columns=3,
                                         height=210, object_fit="cover")
                with gr.Accordion("PENCERE TABLOSU", open=False):
                    tbl = gr.Dataframe(headers=["t (sn)", "P(tehdit)", "karşılaştırma", "işaret"],
                                       interactive=False)

                outputs = [verdict, plot, gal, tbl, rpt_file]
                btn.click(run, [vid, thr_sl, model_sel, win_sl], outputs)
                if sample_v:
                    def _run_v(thr, mc, nw):
                        return (sample_v,) + run(sample_v, thr, mc, nw)
                    ex_v_btn.click(_run_v, [thr_sl, model_sel, win_sl], [vid] + outputs)
                if sample_nv:
                    def _run_nv(thr, mc, nw):
                        return (sample_nv,) + run(sample_nv, thr, mc, nw)
                    ex_nv_btn.click(_run_nv, [thr_sl, model_sel, win_sl], [vid] + outputs)

            with gr.Tab("CANLI İZLEME"):
                live_state = gr.State(new_live_state())
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        cam = gr.Image(label="CANLI KAMERA", sources=["webcam"], streaming=True,
                                       type="numpy", height=290)
                        with gr.Row():
                            l_thr = gr.Slider(0.1, 0.9, value=THRESHOLD, step=0.05, label="EŞİK")
                            l_smooth = gr.Slider(1, 5, value=3, step=1, label="YUMUŞATMA")
                        with gr.Row():
                            l_model = gr.Radio(["auto", "gru", "baseline"], value="auto", label="MODEL")
                            l_sound = gr.Checkbox(value=False, label="Sesli Uyarı (Bip)")
                        reset = gr.Button("OTURUMU SIFIRLA", variant="secondary")
                    with gr.Column(scale=6):
                        l_hud = gr.HTML(live_hud(new_live_state(), THRESHOLD))
                        l_chart = gr.HTML(history_svg([], THRESHOLD))
                        l_gal = gr.Gallery(label="YAKALANAN TEHDİT ANLARI (OTOMATİK)", columns=4,
                                           height=175, object_fit="cover")
                with gr.Accordion("OLAY GEÇMİŞİ", open=False):
                    l_tbl = gr.Dataframe(headers=["saat", "P(tehdit)", "model"], interactive=False)

                cam.stream(live_step, [cam, live_state, l_thr, l_model, l_smooth, l_sound],
                           [l_hud, l_chart, l_gal, l_tbl, live_state],
                           stream_every=LIVE_STREAM_EVERY, time_limit=3600, concurrency_limit=4,
                           show_progress="hidden")
                reset.click(live_reset, None, [l_hud, l_chart, l_gal, l_tbl, live_state])

            with gr.Tab("HAKKINDA"):
                gr.Markdown(about_md())
    return demo


def launch_kwargs():
    return dict(css=CSS, theme=make_theme(), js=FORCE_DARK_JS,
                allowed_paths=[str(DATA), tempfile.gettempdir()])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    build_ui().queue().launch(server_name=a.host, server_port=a.port, **launch_kwargs())
