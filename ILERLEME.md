# ILERLEME
PY = C:\Users\bugra\orkestra\dl-proje\.venv\Scripts\python.exe

- [bitti] İlk ağ engeli (yavaş indirme ve pip hatası) çözüldü; paketler GPU'lu venv içine kuruldu ve 2000 video indirildi.
- [bitti] `src/common.py` (ortak ön işleme), `src/models.py` (baseline + CNN-BiGRU), `src/preprocess.py` (2000/2000 video işlendi, 0 `.fail`).
- [bitti] `src/splits.py` -> `data/splits.json` (1400 train / 300 val / 300 test, sınıf dengeli, tohum 42).
- [bitti] `src/train.py` -> `baseline` (10 epoch, best val_acc 0.9700) ve `gru` (10 epoch, best val_acc 0.9767) eğitildi.
- [bitti] `src/evaluate.py` -> test metrikleri ve grafikler (`baseline`: %96.0 acc / 0.9865 AUC; `gru`: %97.7 acc / 0.9957 AUC).
- [bitti] `scripts/plot_curves.py` & `scripts/error_analysis.py` -> `results/curves.png`, `results/model_comparison.png`, `results/error_samples.png`, `results/error_analysis.json` (baseline 12 hata, gru 7 hata).
- [bitti] `src/app.py` -> Gradio HUD arayüzü (model seçimi, eşik kaydırıcı, CUDA desteği), canlı ekran görüntüleri `results/screens/`.
- [bitti] `tests/test_all.py` -> 13 test (GPU venv'de 13/13 geçti).
- [bitti] `RAPOR.md`, `README.md`, `requirements.txt` tamamlandı.
