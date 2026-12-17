# Tehdit (şiddet) tespiti — Deep Learning dönem projesi

Veri: Kaggle `mohamedmustafa/real-life-violence-situations-dataset` (Violence / NonViolence mp4).
Modeller: (a) baseline = MobileNetV3 + zaman ortalaması, (b) gru = MobileNetV3 + çift yönlü GRU.

## Kurulum
    pip install torch torchvision numpy pillow gradio opencv-python scikit-learn matplotlib pytest kaggle

## Çalıştırma sırası (src/ içinden ya da `python src/xxx.py`)
1. `kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset -p data/raw --unzip`
2. `python src/preprocess.py`  -> data/cache/<Sınıf>/<video>.npy (16x128x128x3 uint8)
3. `python src/splits.py`      -> data/splits.json (video bazında 70/15/15, tohum 42; boş önbellekte hata verir)
4. `python src/train.py --model baseline --epochs 10` ve `--model gru` (yarım kalırsa `--resume`)
   -> results/<model>/{last.pt, best.pt, epoch_NNN.pt, history.csv, history.json}
5. `python src/evaluate.py --model gru` -> results/metrics.json, results/<model>/{confusion_matrix,roc}.png
6. `python src/app.py` -> Gradio HUD arayüzü (results/gru/best.pt, yoksa baseline; ikisi de yoksa uyarı gösterir)
7. `python -m pytest tests -q`

Not: Arayüz teması özgündür; herhangi bir yapımın logosu, adı ya da görseli kullanılmaz.
