# ILERLEME
PY = C:\Users\bugra\orkestra\dl-proje\.venv\Scripts\python.exe

- [bitti] İlk ağ engeli (yavaş indirme ve pip hatası) çözüldü; paketler GPU'lu venv içine kuruldu ve 2000 video indirildi.
- [bitti] `src/common.py` (ortak ön işleme), `src/models.py` (baseline + CNN-BiGRU), `src/preprocess.py` (2000/2000 video işlendi, 0 `.fail`).
- [bitti] `src/splits.py` -> `data/splits.json` (1400 train / 300 val / 300 test, sınıf dengeli, tohum 42).
- [bitti] `src/train.py` -> `baseline` (10 epoch, best val_acc 0.9700) ve `gru` (10 epoch, best val_acc 0.9767) eğitildi.
- [bitti] `src/evaluate.py` -> test metrikleri ve grafikler (`baseline`: %96.0 acc / 0.9865 AUC; `gru`: %97.7 acc / 0.9957 AUC).
- [bitti] `scripts/plot_curves.py` & `scripts/error_analysis.py` -> `results/curves.png`, `results/model_comparison.png`, `results/error_samples.png`, `results/error_analysis.json` (baseline 12 hata, gru 7 hata).
- [bitti] `src/app.py` -> Gradio HUD arayüzü (model seçimi, eşik kaydırıcı, CUDA desteği), canlı ekran görüntüleri `results/screens/`.
- [bitti] Webcam/`.webm` sıralı video çözme düzeltmesi (`src/common.py`), kullanışlı HUD arayüzü (`src/app.py`: tek ekranda akış, tek tık örnek klipler, tehdit anları galerisi, `gru` vs `baseline` karşılaştırma, JSON rapor, 4. kareden hızlı canlı izleme, yumuşatma, otomatik olay/kare kaydı, sesli uyarı), 4 ekran görüntüsü (`results/screens/01..04`).
- [bitti] Sadeleştirilmiş canlı web uygulaması (`src/web_app.py`, `src/static/index.html`): sahte demo döngüleri kaldırıldı; Webcam, Canlı MOBESE/Sekme yakalama (`getDisplayMedia`), IP/Telefon kamerası (`rtsp://`/`http://`) ve Video Dosyası Tarama; 2 ekran görüntüsü (`results/screens/01_live_home.png`, `02_video_scan.png`).
- [bitti] `tests/test_all.py` -> 16 test (GPU venv'de 16/16 geçti).
- [bitti] `RAPOR.md`, `README.md`, `requirements.txt` tamamlandı.
