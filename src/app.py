"""Gözetim HUD arayüzü (Gradio). Video yükle -> pencere bazında tehdit olasılığı, zaman çizelgesi, karar.
Özgün tema; herhangi bir dizinin logosu/adı/görseli kullanılmaz."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, prepare, read_video_frames, N_FRAMES
from models import build

MODEL_PREF = ["gru", "baseline"]   # train.py çıktısı: results/<model>/best.pt
THRESHOLD = 0.5
MAX_WINDOWS = 24
_cache = {}


class NoCheckpoint(RuntimeError):
    pass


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = f"{p}:{device}"
    if key not in _cache:
        ck = torch.load(p, map_location=device)
        m = build(name, pretrained=False); m.load_state_dict(ck["model"])
        _cache[key] = (name, m.to(device).eval())
    return _cache[key]


@torch.no_grad()
def analyze(video_path, results_dir=None, n_windows=MAX_WINDOWS, reader=read_video_frames,
            threshold=THRESHOLD, model_name=None):
    """Döner: dict(model, times, probs, max_prob, mean_prob, verdict, duration, threshold). Checkpoint yoksa NoCheckpoint."""
    name, model = load(results_dir, model_name=model_name)
    device = next(model.parameters()).device
    _, meta = reader(video_path, n=1)  # yalnız meta
    total = meta["frames"]; fps = meta["fps"] or 25.0
    n_windows = max(1, min(n_windows, total // N_FRAMES or 1))
    edges = np.linspace(0, total, n_windows + 1).astype(int)
    probs, times = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        fr, _ = reader(video_path, n=N_FRAMES, start=int(a), end=max(int(b), int(a) + 1))
        p = torch.softmax(model(prepare(fr, device=device)), 1)[0, 1].item()
        probs.append(p); times.append(float((a + b) / 2 / fps))
    mx = max(probs)
    return dict(model=name, times=times, probs=probs, max_prob=mx, mean_prob=float(np.mean(probs)),
                verdict="THREAT" if mx >= threshold else "CLEAR", duration=float(total / fps),
                threshold=float(threshold))


def timeline_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    thr = res.get("threshold", THRESHOLD)
    fig, ax = plt.subplots(figsize=(7, 2.6), facecolor="#0a0d10")
    ax.set_facecolor("#0a0d10")
    t, p = res["times"], res["probs"]
    ax.plot(t, p, color="#f2c230", lw=1.6, marker="s", ms=3.5)
    ax.fill_between(t, p, thr, where=np.array(p) >= thr, color="#e0322b", alpha=0.45)
    ax.axhline(thr, color="#e0322b", ls="--", lw=0.9)
    ax.set_ylim(0, 1.02); ax.set_xlabel("t (s)", color="#8aa0a8"); ax.set_ylabel("P(threat)", color="#8aa0a8")
    ax.tick_params(colors="#8aa0a8")
    for s in ax.spines.values():
        s.set_color("#2a3a40")
    ax.grid(color="#1b262b", lw=0.5)
    fig.tight_layout()
    return fig


def hud_html(res=None, msg=None):
    if msg:
        return f'<div class="hud-box warn"><div class="hud-tag">[ SYSTEM ]</div><div>{msg}</div></div>'
    if res is None:
        return '<div class="hud-box"><div class="hud-tag">[ STANDBY ]</div><div>AWAITING FEED</div></div>'
    cls = "threat" if res["verdict"] == "THREAT" else "clear"
    thr = res.get("threshold", THRESHOLD)
    return (f'<div class="hud-box {cls}"><div class="hud-tag">[ ASSESSMENT ]</div>'
            f'<div class="hud-big">{res["verdict"]}</div>'
            f'<div>peak {res["max_prob"]*100:.1f}% &middot; mean {res["mean_prob"]*100:.1f}% &middot; '
            f'thr {thr*100:.0f}% &middot; {len(res["probs"])} windows &middot; '
            f'{res["duration"]:.1f}s &middot; model:{res["model"]}</div></div>')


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
    rows = [[f"{t:.1f}", f"{p*100:.1f}%", "THREAT" if p >= thr else "-"] for t, p in zip(res["times"], res["probs"])]
    return hud_html(res), timeline_figure(res), rows


CSS = """
body, .gradio-container { background:#06090b !important; color:#c8d6da !important;
  font-family: 'Consolas','Courier New',monospace !important; }
.hud-title { letter-spacing:.35em; color:#f2c230; border-bottom:1px solid #2a3a40; padding-bottom:6px; }
.hud-box { border:1px solid #2a3a40; padding:14px; background:#0a0d10; position:relative; }
.hud-box::before { content:''; position:absolute; top:-1px; left:-1px; width:14px; height:14px;
  border-top:2px solid #f2c230; border-left:2px solid #f2c230; }
.hud-tag { color:#8aa0a8; font-size:.75em; letter-spacing:.2em; }
.hud-big { font-size:2.2em; letter-spacing:.3em; margin:6px 0; }
.hud-box.threat { border-color:#e0322b; } .hud-box.threat .hud-big { color:#e0322b; }
.hud-box.clear .hud-big { color:#f2c230; } .hud-box.warn { border-color:#f2c230; color:#f2c230; }
@media (max-width:600px){ .hud-big{font-size:1.5em;} }
"""


def build_ui():
    import gradio as gr
    with gr.Blocks(title="THREAT WATCH") as demo:
        gr.HTML('<h2 class="hud-title">// THREAT WATCH &mdash; VIDEO ANALYSIS</h2>')
        with gr.Row():
            with gr.Column():
                vid = gr.Video(label="FEED INPUT")
                with gr.Row():
                    model_sel = gr.Radio(["auto", "gru", "baseline"], value="auto", label="MODEL")
                    thr_sl = gr.Slider(0.1, 0.9, value=THRESHOLD, step=0.05, label="THRESHOLD")
                btn = gr.Button("ANALYZE", variant="primary")
            with gr.Column():
                verdict = gr.HTML(hud_html()); plot = gr.Plot(label="THREAT TIMELINE")
        tbl = gr.Dataframe(headers=["t (s)", "P(threat)", "flag"], label="WINDOWS")
        btn.click(run, [vid, thr_sl, model_sel], [verdict, plot, tbl])
    return demo


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    build_ui().launch(server_name=a.host, server_port=a.port, css=CSS)
