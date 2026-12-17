"""THREAT WATCH — Gözetim HUD arayüzü (Gradio).
- VİDEO ANALİZİ: dosya yükle ya da webcam'den kaydet -> pencere bazında tehdit olasılığı, zaman çizelgesi, karar.
- CANLI İZLEME: webcam akışı -> son 16 karelik kayan pencere ile anlık tehdit olasılığı.
Özgün tema; herhangi bir dizinin/filmin logosu, adı ya da görseli kullanılmaz."""
import html as _html
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import (RESULTS, RAW, DATA, CACHE_SIZE, N_FRAMES, prepare, read_all_frames,
                    sample_window)
from models import build

MODEL_PREF = ["gru", "baseline"]   # train.py çıktısı: results/<model>/best.pt
THRESHOLD = 0.5
MAX_WINDOWS = 24
LIVE_HISTORY = 90                  # canlı grafikte tutulan ölçüm sayısı
LIVE_STREAM_EVERY = 0.3            # sn; 16 kare ~4.8 sn'yi kapsar (eğitim kliplerine yakın)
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


# ----------------------------------------------------------------------------- video analizi
@torch.no_grad()
def analyze(video_path, results_dir=None, n_windows=MAX_WINDOWS, loader=read_all_frames,
            threshold=THRESHOLD, model_name=None):
    """Videoyu BİR KEZ sıralı çözer (webm/mp4 aynı yol, seek yok), sonra pencereleri bellekten kurar.
    Döner: dict(model, times, probs, max_prob, mean_prob, verdict, duration, threshold, threat_ratio)."""
    name, model = load(results_dir, model_name=model_name)
    frames, meta = loader(video_path)
    if not frames:
        raise ValueError("videodan kare okunamadı")
    kept = len(frames)
    fps = meta.get("fps") or 30.0
    step = meta.get("step", 1) or 1
    duration = meta.get("duration") or (meta.get("frames", kept * step) / fps)
    n_windows = max(1, min(n_windows, kept // N_FRAMES or 1))
    edges = np.linspace(0, kept, n_windows + 1).astype(int)
    probs, times = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        clip = sample_window(frames, int(a), max(int(b), int(a) + 1))
        probs.append(predict_clip(model, clip))
        times.append(float((a + b) / 2 * step / fps))
    mx = max(probs)
    return dict(model=name, times=times, probs=probs, max_prob=mx, mean_prob=float(np.mean(probs)),
                verdict="THREAT" if mx >= threshold else "CLEAR", duration=float(duration),
                threshold=float(threshold),
                threat_ratio=float(np.mean(np.array(probs) >= threshold)))


def timeline_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    thr = res.get("threshold", THRESHOLD)
    bg = "#0b1014"
    fig, ax = plt.subplots(figsize=(7.2, 2.8), facecolor=bg)
    ax.set_facecolor(bg)
    t, p = np.array(res["times"]), np.array(res["probs"])
    ax.fill_between(t, 0, p, color="#f2c230", alpha=0.10)
    ax.fill_between(t, thr, p, where=p >= thr, color="#ff3b30", alpha=0.45, interpolate=True)
    ax.plot(t, p, color="#f2c230", lw=1.8, marker="o", ms=3.5, mfc="#0b1014", mec="#f2c230")
    ax.axhline(thr, color="#ff3b30", ls="--", lw=1.0)
    ax.text(t.min() if len(t) else 0, thr + 0.03, f"eşik {thr:.2f}", color="#ff6a5f", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("zaman (sn)", color="#7f949c"); ax.set_ylabel("P(tehdit)", color="#7f949c")
    ax.tick_params(colors="#7f949c", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#1f2c33")
    ax.grid(color="#16222a", lw=0.6)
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
                '<div class="hud-sub">Bir video yükleyin ya da webcam ile kaydedip ANALİZ ET\'e basın.</div></div>')
    thr = res.get("threshold", THRESHOLD)
    cls = "threat" if res["verdict"] == "THREAT" else "clear"
    label = "THREAT" if cls == "threat" else "CLEAR"
    stats = "".join([
        _stat("tepe", f'{res["max_prob"]*100:.1f}%'),
        _stat("ortalama", f'{res["mean_prob"]*100:.1f}%'),
        _stat("tehdit oranı", f'{res.get("threat_ratio", 0)*100:.0f}%'),
        _stat("pencere", f'{len(res["probs"])}'),
        _stat("süre", f'{res["duration"]:.1f} sn'),
        _stat("model", res["model"]),
    ])
    return (f'<div class="hud-card {cls}"><div class="hud-tag">[ ASSESSMENT ]'
            f'<span class="thr">eşik {thr*100:.0f}%</span></div>'
            f'<div class="hud-big">{label}</div>{_gauge(res["max_prob"], thr)}'
            f'<div class="stats">{stats}</div></div>')


def run(video, threshold=THRESHOLD, model_choice="auto"):
    if video is None:
        return hud_html(msg="Video yüklenmedi."), None, []
    m_name = None if model_choice == "auto" else model_choice
    try:
        res = analyze(video, threshold=float(threshold), model_name=m_name)
    except NoCheckpoint as e:
        return hud_html(msg=f"MODEL YOK: {e}"), None, []
    except Exception as e:
        return hud_html(msg=f"Analiz hatası: {e}"), None, []
    thr = res["threshold"]
    rows = [[f"{t:.1f}", f"{p*100:.1f}%", "THREAT" if p >= thr else "-"]
            for t, p in zip(res["times"], res["probs"])]
    return hud_html(res), timeline_figure(res), rows


# ----------------------------------------------------------------------------- canlı izleme
def new_live_state():
    return {"buf": [], "hist": [], "t0": None, "n": 0}


def history_svg(hist, thr, w=640, h=150):
    """Hafif SVG çizgi grafiği (her akış adımında matplotlib çizmemek için)."""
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
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="{"dot-hot" if hist[-1] >= thr else "dot"}"/>')
    parts.append("</svg>")
    return '<div class="live-chart"><div class="hud-tag">[ CANLI P(tehdit) ]</div>' + "".join(parts) + "</div>"


def live_hud(state, thr, model=None, msg=None):
    if msg:
        return hud_html(msg=msg)
    n_buf = len(state["buf"])
    if not state["hist"]:
        return ('<div class="hud-card idle"><div class="hud-tag">[ CANLI ]</div>'
                f'<div class="hud-big">TAMPON {n_buf}/{N_FRAMES}</div>'
                '<div class="hud-sub">Kamerayı açın; 16 kare toplanınca analiz başlar.</div></div>')
    p = state["hist"][-1]
    cls = "threat" if p >= thr else "clear"
    label = "THREAT" if cls == "threat" else "CLEAR"
    elapsed = time.time() - state["t0"] if state["t0"] else 0.0
    recent = state["hist"][-10:]
    stats = "".join([
        _stat("anlık", f"{p*100:.1f}%"),
        _stat("son 10 ort.", f"{np.mean(recent)*100:.1f}%"),
        _stat("tepe", f"{max(state['hist'])*100:.1f}%"),
        _stat("ölçüm", f"{len(state['hist'])}"),
        _stat("süre", f"{elapsed:.0f} sn"),
        _stat("model", model or "-"),
    ])
    return (f'<div class="hud-card {cls} live"><div class="hud-tag">[ CANLI ]<span class="rec">● REC</span>'
            f'<span class="thr">eşik {thr*100:.0f}%</span></div>'
            f'<div class="hud-big">{label}</div>{_gauge(p, thr)}<div class="stats">{stats}</div></div>')


@torch.no_grad()
def live_step(frame, state, threshold=THRESHOLD, model_choice="auto", results_dir=None):
    """Webcam'den gelen tek RGB kare (H,W,3) -> (hud_html, grafik_html, state).
    Son N_FRAMES kare kayan pencerede tutulur; tampon dolunca her adımda tahmin yapılır."""
    state = state if isinstance(state, dict) and "buf" in state else new_live_state()
    thr = float(threshold)
    if frame is None:
        return live_hud(state, thr), history_svg(state["hist"], thr), state
    fr = np.asarray(frame)
    if fr.ndim == 2:
        fr = np.stack([fr] * 3, -1)
    fr = fr[..., :3].astype(np.uint8)
    # Gradio webcam RGB verir -> BGR dönüşümü YOK; eğitimle aynı INTER_AREA yeniden boyutlandırma.
    state["buf"].append(cv2.resize(fr, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA))
    state["buf"] = state["buf"][-N_FRAMES:]
    state["n"] += 1
    if state["t0"] is None:
        state["t0"] = time.time()
    m_name = None if model_choice == "auto" else model_choice
    try:
        name, model = load(results_dir, model_name=m_name)
    except NoCheckpoint as e:
        return live_hud(state, thr, msg=f"MODEL YOK: {e}"), history_svg(state["hist"], thr), state
    if len(state["buf"]) < N_FRAMES:
        return live_hud(state, thr, name), history_svg(state["hist"], thr), state
    p = predict_clip(model, np.stack(state["buf"]))
    state["hist"] = (state["hist"] + [p])[-LIVE_HISTORY:]
    return live_hud(state, thr, name), history_svg(state["hist"], thr), state


def live_reset():
    st = new_live_state()
    return live_hud(st, THRESHOLD), history_svg([], THRESHOLD), st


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
- Video **bir kez** baştan sona çözülür (webcam `.webm` kayıtları dahil), en fazla {MAX_WINDOWS} zaman penceresine bölünür.
- Her pencereden eşit aralıklı **{N_FRAMES} kare** alınır, 112×112 merkez kırpma + ImageNet normalizasyonu uygulanır.
- `gru` modeli kare özelliklerini çift yönlü GRU ile zaman içinde birleştirir; `baseline` sadece ortalama alır.
- Herhangi bir pencerede **P(tehdit) ≥ eşik** ise karar `THREAT` olur.
- **Canlı izleme:** webcam karesi her ~{LIVE_STREAM_EVERY} sn'de alınır, son {N_FRAMES} kare (~{LIVE_STREAM_EVERY*N_FRAMES:.1f} sn) üzerinden anlık tahmin yapılır.

### Test kümesi sonuçları (n = 300)
{table}

> Not: Model 2000 kısa (≈5 sn) klip üzerinde eğitildi; kalabalık ve temaslı spor sahnelerinde yanlış alarm verebilir.
"""


CSS = """
:root, .dark { --hud-bg:#05080a; --hud-panel:#0b1014; --hud-line:#1f2c33; --hud-dim:#7f949c;
  --hud-text:#d3e0e4; --hud-amber:#f2c230; --hud-red:#ff3b30; --hud-green:#3ddc84; }
body, .gradio-container { background:radial-gradient(1200px 600px at 10% -10%, #10202a 0%, var(--hud-bg) 55%) !important;
  color:var(--hud-text) !important; font-family:'JetBrains Mono','Consolas','Courier New',monospace !important; }
.gradio-container { max-width:1280px !important; }
.hud-header { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap;
  border-bottom:1px solid var(--hud-line); padding:6px 2px 12px; margin-bottom:4px; }
.hud-title { font-size:1.9em; letter-spacing:.35em; color:var(--hud-amber); text-shadow:0 0 18px rgba(242,194,48,.25); }
.hud-subtitle { color:var(--hud-dim); font-size:.8em; letter-spacing:.18em; margin-top:4px; }
.badges { display:flex; gap:8px; flex-wrap:wrap; }
.badge { border:1px solid var(--hud-line); background:var(--hud-panel); color:var(--hud-dim); padding:4px 10px;
  font-size:.72em; letter-spacing:.14em; border-radius:2px; }
.badge.ok { color:var(--hud-green); border-color:rgba(61,220,132,.35); }
.hud-card { border:1px solid var(--hud-line); padding:16px 18px; background:linear-gradient(180deg,#0d141a,#090d11);
  position:relative; border-radius:3px; min-height:178px; }
.hud-card::before, .hud-card::after { content:''; position:absolute; width:16px; height:16px; }
.hud-card::before { top:-1px; left:-1px; border-top:2px solid var(--hud-amber); border-left:2px solid var(--hud-amber); }
.hud-card::after { bottom:-1px; right:-1px; border-bottom:2px solid var(--hud-amber); border-right:2px solid var(--hud-amber); }
.hud-tag { color:var(--hud-dim); font-size:.72em; letter-spacing:.22em; display:flex; gap:12px; align-items:center; }
.hud-tag .thr { margin-left:auto; } .hud-tag .rec { color:var(--hud-red); animation:blink 1.2s infinite; }
.hud-big { font-size:2.4em; letter-spacing:.32em; margin:8px 0 10px; color:var(--hud-text); }
.hud-sub, .hud-msg { color:var(--hud-dim); font-size:.9em; }
.hud-card.threat { border-color:rgba(255,59,48,.7); box-shadow:0 0 0 1px rgba(255,59,48,.15), 0 0 32px rgba(255,59,48,.18) inset; }
.hud-card.threat .hud-big { color:var(--hud-red); text-shadow:0 0 16px rgba(255,59,48,.45); }
.hud-card.threat::before, .hud-card.threat::after { border-color:var(--hud-red); }
.hud-card.clear .hud-big { color:var(--hud-green); text-shadow:0 0 14px rgba(61,220,132,.3); }
.hud-card.warn { border-color:var(--hud-amber); } .hud-card.warn .hud-msg { color:var(--hud-amber); }
.hud-card.idle .hud-big { color:var(--hud-amber); font-size:1.6em; }
.gauge { position:relative; height:10px; background:#141d23; border:1px solid var(--hud-line); border-radius:2px; overflow:hidden; }
.gauge-fill { height:100%; transition:width .25s ease; }
.gauge-fill.cool { background:linear-gradient(90deg,#1e6f4c,var(--hud-green)); }
.gauge-fill.hot { background:linear-gradient(90deg,#b8860b,var(--hud-red)); }
.gauge-mark { position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--hud-amber); }
.stats { display:grid; grid-template-columns:repeat(3,1fr); gap:8px 14px; margin-top:14px; }
.stat { display:flex; flex-direction:column; border-left:2px solid var(--hud-line); padding-left:8px; }
.stat span { color:var(--hud-dim); font-size:.68em; letter-spacing:.16em; text-transform:uppercase; }
.stat b { font-weight:600; font-size:1.02em; }
.live-chart { border:1px solid var(--hud-line); background:var(--hud-panel); padding:10px 12px; border-radius:3px; }
.live-svg { width:100%; height:150px; display:block; margin-top:6px; }
.live-svg .line { fill:none; stroke:var(--hud-amber); stroke-width:2; vector-effect:non-scaling-stroke; }
.live-svg .area { fill:rgba(242,194,48,.10); }
.live-svg .thr-line { stroke:var(--hud-red); stroke-dasharray:6 5; stroke-width:1; vector-effect:non-scaling-stroke; }
.live-svg .dot { fill:var(--hud-green); } .live-svg .dot-hot { fill:var(--hud-red); }
#analyze-btn { letter-spacing:.3em; font-weight:700; min-height:48px; }
.tab-nav button, button[role=tab] { letter-spacing:.18em !important; }
@keyframes blink { 50% { opacity:.25; } }
@media (max-width:700px){ .hud-title{font-size:1.3em;} .hud-big{font-size:1.6em;} .stats{grid-template-columns:repeat(2,1fr);} }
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


def example_videos():
    out = []
    for rel in ["Violence/V_121.mp4", "NonViolence/NV_120.mp4"]:
        hits = sorted(RAW.rglob(Path(rel).name)) if RAW.exists() else []
        hits = [h for h in hits if h.parent.name == Path(rel).parent.name]
        if hits:
            out.append(str(hits[0]))
    return out


def build_ui():
    import gradio as gr
    with gr.Blocks(title="THREAT WATCH") as demo:
        gr.HTML(header_html())
        with gr.Tabs():
            with gr.Tab("VİDEO ANALİZİ"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        vid = gr.Video(label="FEED INPUT — yükle ya da webcam ile kaydet",
                                       sources=["upload", "webcam"], height=320)
                        with gr.Accordion("AYARLAR", open=True):
                            with gr.Row():
                                model_sel = gr.Radio(["auto", "gru", "baseline"], value="auto", label="MODEL")
                                thr_sl = gr.Slider(0.1, 0.9, value=THRESHOLD, step=0.05, label="EŞİK")
                        btn = gr.Button("ANALİZ ET", variant="primary", elem_id="analyze-btn")
                        ex = example_videos()
                        if ex:
                            gr.Examples(examples=[[p] for p in ex], inputs=[vid], label="ÖRNEK KLİPLER")
                    with gr.Column(scale=6):
                        verdict = gr.HTML(hud_html())
                        plot = gr.Plot(label="THREAT TIMELINE")
                tbl = gr.Dataframe(headers=["t (sn)", "P(tehdit)", "işaret"], label="PENCERELER",
                                   interactive=False)
                btn.click(run, [vid, thr_sl, model_sel], [verdict, plot, tbl])

            with gr.Tab("CANLI İZLEME"):
                live_state = gr.State(new_live_state())
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        cam = gr.Image(label="CANLI KAMERA", sources=["webcam"], streaming=True,
                                       type="numpy", height=320)
                        with gr.Row():
                            l_model = gr.Radio(["auto", "gru", "baseline"], value="auto", label="MODEL")
                            l_thr = gr.Slider(0.1, 0.9, value=THRESHOLD, step=0.05, label="EŞİK")
                        reset = gr.Button("SIFIRLA", variant="secondary")
                        gr.Markdown(f"Kameraya izin verip kaydı başlatın. Her ~{LIVE_STREAM_EVERY} sn'de bir kare alınır; "
                                    f"son {N_FRAMES} kare dolunca anlık tahmin başlar.")
                    with gr.Column(scale=6):
                        l_hud = gr.HTML(live_hud(new_live_state(), THRESHOLD))
                        l_chart = gr.HTML(history_svg([], THRESHOLD))
                cam.stream(live_step, [cam, live_state, l_thr, l_model], [l_hud, l_chart, live_state],
                           stream_every=LIVE_STREAM_EVERY, time_limit=3600, concurrency_limit=4,
                           show_progress="hidden")
                reset.click(live_reset, None, [l_hud, l_chart, live_state])

            with gr.Tab("HAKKINDA"):
                gr.Markdown(about_md())
    return demo


def launch_kwargs():
    return dict(css=CSS, theme=make_theme(), js=FORCE_DARK_JS, allowed_paths=[str(DATA)])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    build_ui().queue().launch(server_name=a.host, server_port=a.port, **launch_kwargs())
