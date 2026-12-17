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


def find_checkpoint(results_dir=None):
    results_dir = RESULTS if results_dir is None else results_dir
    for m in MODEL_PREF:
        p = Path(results_dir) / m / "best.pt"
        if p.exists():
            return m, p
    return None, None


def load(results_dir=None):
    name, p = find_checkpoint(results_dir)
    if p is None:
        raise NoCheckpoint("Eğitilmiş model bulunamadı (results/<model>/best.pt). "
                           "Önce src/train.py çalıştırın; rastgele tahmin üretilmez.")
    key = str(p)
    if key not in _cache:
        ck = torch.load(p, map_location="cpu")
        m = build(name, pretrained=False); m.load_state_dict(ck["model"])
        _cache[key] = (name, m.eval())
    return _cache[key]


@torch.no_grad()
def analyze(video_path, results_dir=None, n_windows=MAX_WINDOWS, reader=read_video_frames):
    """Döner: dict(model, times, probs, max_prob, verdict, duration). Checkpoint yoksa NoCheckpoint."""
    name, model = load(results_dir)
    _, meta = reader(video_path, n=1)  # yalnız meta
    total = meta["frames"]; fps = meta["fps"] or 25.0
    n_windows = max(1, min(n_windows, total // N_FRAMES or 1))
    edges = np.linspace(0, total, n_windows + 1).astype(int)
    probs, times = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        fr, _ = reader(video_path, n=N_FRAMES, start=int(a), end=max(int(b), int(a) + 1))
        p = torch.softmax(model(prepare(fr)), 1)[0, 1].item()
        probs.append(p); times.append(float((a + b) / 2 / fps))
    mx = max(probs)
    return dict(model=name, times=times, probs=probs, max_prob=mx, mean_prob=float(np.mean(probs)),
                verdict="THREAT" if mx >= THRESHOLD else "CLEAR", duration=float(total / fps))


def timeline_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 2.6), facecolor="#0a0d10")
    ax.set_facecolor("#0a0d10")
    t, p = res["times"], res["probs"]
    ax.plot(t, p, color="#f2c230", lw=1.5, marker="s", ms=3)
    ax.fill_between(t, p, THRESHOLD, where=np.array(p) >= THRESHOLD, color="#e0322b", alpha=0.45)
    ax.axhline(THRESHOLD, color="#e0322b", ls="--", lw=0.8)
    ax.set_ylim(0, 1); ax.set_xlabel("t (s)", color="#8aa0a8"); ax.set_ylabel("P(threat)", color="#8aa0a8")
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
    return (f'<div class="hud-box {cls}"><div class="hud-tag">[ ASSESSMENT ]</div>'
            f'<div class="hud-big">{res["verdict"]}</div>'
            f'<div>peak {res["max_prob"]*100:.1f}% &middot; mean {res["mean_prob"]*100:.1f}% &middot; '
            f'{len(res["probs"])} windows &middot; {res["duration"]:.1f}s &middot; model:{res["model"]}</div></div>')


def run(video):
    if video is None:
        return hud_html(msg="Video yüklenmedi."), None, []
    try:
        res = analyze(video)
    except NoCheckpoint as e:
        return hud_html(msg=f"MODEL YOK: {e}"), None, []
    except Exception as e:
        return hud_html(msg=f"Analiz hatası: {e}"), None, []
    rows = [[f"{t:.1f}", f"{p*100:.1f}%", "THREAT" if p >= THRESHOLD else "-"] for t, p in zip(res["times"], res["probs"])]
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
                vid = gr.Video(label="FEED INPUT"); btn = gr.Button("ANALYZE", variant="primary")
            with gr.Column():
                verdict = gr.HTML(hud_html()); plot = gr.Plot(label="THREAT TIMELINE")
        tbl = gr.Dataframe(headers=["t (s)", "P(threat)", "flag"], label="WINDOWS")
        btn.click(run, vid, [verdict, plot, tbl])
    return demo


if __name__ == "__main__":
    build_ui().launch(css=CSS)
