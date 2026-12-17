# Tehdit (şiddet) tespiti — Deep Learning dönem projesi

Veri: Kaggle `mohamedmustafa/real-life-violence-situations-dataset` (Violence / NonViolence mp4, 2000 video; 1400/300/300 bölme).
Modeller: (a) `baseline` = MobileNetV3-Large + zaman ortalaması (~2.97M param), (b) `gru` = MobileNetV3-Large + çift yönlü GRU (~4.84M param).

Detaylı sonuçlar ve hata analizi için: [RAPOR.md](RAPOR.md).

## Test Sonuçları (`n = 300`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 96.0% | 96.0% | 96.0% | 96.0% | 0.9865 |
| `gru` | **97.7%** | **97.4%** | **98.0%** | **97.7%** | **0.9957** |

## Kurulum
    pip install -r requirements.txt

## Çalıştırma sırası (proje kökünden `python src/xxx.py`)
1. `kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset -p data/raw --unzip`
2. `python src/preprocess.py`  -> `data/cache/<Sınıf>/<video>.npy` (16x128x128x3 uint8)
3. `python src/splits.py`      -> `data/splits.json` (video bazında 70/15/15, tohum 42; boş önbellekte hata verir)
4. `python src/train.py --model baseline --epochs 10` ve `--model gru` (yarım kalırsa `--resume`)
   -> `results/<model>/{last.pt, best.pt, epoch_NNN.pt, history.csv, history.json}`
5. `python src/evaluate.py --model baseline` ve `--model gru` -> `results/metrics.json`, `results/<model>/{confusion_matrix,roc}.png`
6. `python scripts/plot_curves.py` -> `results/curves.png`
7. `python scripts/error_analysis.py` -> `results/{error_analysis.json, model_comparison.png, error_samples.png}`
8. `python src/web_app.py [--host 127.0.0.1 --port 7865]` -> **THREAT WATCH Canlı Web Uygulaması**: Kendi kameranı (Webcam), tarayıcıda açık herhangi bir **canlı MOBESE / şehir kamerası sekmesini** (`getDisplayMedia`), yerel **IP/telefon kamerasını** (`rtsp://` / `http://`) veya bilgisayardaki video dosyalarını gerçek zamanlı izler; şiddet algılandığında 5 sn'lik `.mp4` klibini otomatik kaydeder.
9. `python -m pytest tests -q`

Not: Arayüz teması özgündür; herhangi bir yapımın logosu, adı ya da görseli kullanılmaz.
