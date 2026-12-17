# Tehdit (Şiddet) Tespiti — Derin Öğrenme Proje Raporu

## 1. Amaç
Bu proje, gözetim ve video akışlarında fiziksel şiddet / tehdit içeren sahneleri otomatik olarak tespit etmeyi amaçlar. Zamansal bilgiyi göz ardı eden bir taban model (**MobileNetV3-Large + Zaman Ortalaması**) ile kareler arası hareket ve ardışık bağlamı modelleyen ana model (**MobileNetV3-Large + Çift Yönlü GRU**) aynı veri bölmesi ve ön işleme hattı üzerinde karşılaştırılmıştır. Ayrıca eğitilen modelleri son kullanıcıya sunan bir Gradio HUD video analiz arayüzü geliştirilmiştir.

---

## 2. Veri Seti ve Bölme Stratejisi
- **Kaynak:** Kaggle `mohamedmustafa/real-life-violence-situations-dataset`
- **Sınıflar:** `NonViolence` (etiket `0`) ve `Violence` (etiket `1`)
- **Toplam Video:** 2000 video (1000 `NonViolence`, 1000 `Violence`; önbellek çıkarımında başarısız dosya sayısı: `0 .fail`)
- **Video İstatistikleri:**
  - Süre medyanı: **5.0 sn** (min: `1.0 sn`, maks: `375.73 sn`)
  - FPS medyanı: **29.0**
  - Kare sayısı medyanı: **132** (min: `29`, maks: `11272`)
- **Bölme (`data/splits.json`):** Video düzeyinde (`bir videonun tüm kareleri tek bir bölmede kalacak şekilde`), sınıf dengeli, sabit tohumlu (`SEED=42`) %70 / %15 / %15 ayrım uygulanmıştır:
  - **Eğitim (`train`):** 1400 video (700 `NonViolence`, 700 `Violence`)
  - **Doğrulama (`val`):** 300 video (150 `NonViolence`, 150 `Violence`)
  - **Test (`test`):** 300 video (150 `NonViolence`, 150 `Violence`)
  - Veri sızıntısı olmadığı `splits.check_no_leak` ile doğrulanmıştır.

---

## 3. Ön İşleme ve Veri Artırma
Tüm aşamalar (`train.py`, `evaluate.py`, `app.py`) ortak `src/common.py` fonksiyonlarını kullanır:
1. **Kare Örnekleme:** Her videodan eşit aralıklı `N_FRAMES = 16` kare çıkarılır (`uniform_indices`).
2. **Önbellekleme (`src/preprocess.py`):** Kareler `INTER_AREA` ile `128×128` RGB `uint8` tensörlerine dönüştürülüp `data/cache/<Sınıf>/<video>.npy` olarak kaydedilir.
3. **Kırpma ve Artırma (`prepare`):**
   - **Eğitim (`train=True`):** Video boyunca tutarlı olmak üzere rastgele `112×112` kırpma, %50 olasılıkla yatay çevirme ve rastgele parlaklık/kontrast ölçekleme uygulanır.
   - **Doğrulama / Test / Çıkarım (`train=False`):** Merkez `112×112` kırpma uygulanır.
4. **Normalizasyon:** `[0, 1]` ölçeklemesinin ardından ImageNet ortalama ve standart sapması ile normalize edilir.

---

## 4. Model Mimarileri ve Eğitim Ayarları

| Model | Mimari Özeti | Parametre Sayısı |
| :--- | :--- | :---: |
| **`baseline`** (`MeanPoolModel`) | ImageNet ön eğitimli MobileNetV3-Large (kare başına 960 boyut) → Zaman ortalaması → Dropout(0.3) → Linear(960, 2) | **2.973.874** (~2.97M) |
| **`gru`** (`CnnGru`) | Aynı MobileNetV3-Large omurgası → Çift yönlü GRU (`hidden=256`, çıkış `512`) → Zaman ortalaması → Dropout(0.3) → Linear(512, 2) | **4.843.826** (~4.84M) |

### Eğitim Hiperparametreleri
- **Epoch:** 10
- **Optimizasyon:** AdamW (`lr = 3e-4`, `weight_decay = 1e-4`)
- **Kayıp Fonksiyonu:** `CrossEntropyLoss`
- **Batch Boyutu:** 16 (`CUDA AMP` karma duyarlılık aktif)
- **En İyi Doğrulama Doğruluğu (`val_acc`):**
  - `baseline`: **0.9700** (6. epoch)
  - `gru`: **0.9767** (10. epoch)

---

## 5. Test Kümesi Sonuçları (`n = 300`, eşik = `0.50`)

| Model | Accuracy | Precision | Recall | F1-Skoru | ROC-AUC | Karışıklık Matrisi `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | 0.9600 (%96.0) | 0.9600 (%96.0) | 0.9600 (%96.0) | 0.9600 (%96.0) | 0.9865 | `[[144, 6], [6, 144]]` |
| **`gru`** | **0.9767 (%97.7)** | **0.9735 (%97.4)** | **0.9800 (%98.0)** | **0.9767 (%97.7)** | **0.9957** | **`[[146, 4], [3, 147]]`** |

Zamansal model (`gru`), `baseline` modele kıyasla test doğruluğunu **+1.67 puan**, F1 skorunu **+1.67 puan** ve ROC-AUC değerini **0.9865 → 0.9957** seviyesine yükseltmiştir.

### Eğitim Eğrileri ve Model Karşılaştırması
![Eğitim ve Doğrulama Eğrileri](results/curves.png)
![Model Karşılaştırması](results/model_comparison.png)

### Karışıklık Matrisleri ve ROC Eğrileri
| Baseline (`MeanPoolModel`) | Ana Model (`CnnGru`) |
| :---: | :---: |
| ![Baseline CM](results/baseline/confusion_matrix.png) | ![GRU CM](results/gru/confusion_matrix.png) |
| ![Baseline ROC](results/baseline/roc.png) | ![GRU ROC](results/gru/roc.png) |

---

## 6. Hata Analizi
Test kümesindeki 300 video üzerinde yapılan hata analizi ([results/error_analysis.json](results/error_analysis.json)):
- **Toplam Hata:** `baseline` **12 hata** (6 FP, 6 FN), `gru` **7 hata** (4 FP, 3 FN).
- **GRU'nun İyileştirdiği Örnekler (7 video):** `baseline`'ın hata yaptığı 7 video (`NV_138`, `NV_354`, `NV_365`, `NV_976`, `V_709`, `V_718`, `V_738`) `gru` tarafından doğru sınıflandırılmıştır.
- **GRU'da Yeni Oluşan Hatalar (2 video):** `NV_226` (tenis maçı) ve `NV_559` (Avustralya futbolu).
- **Ortak Hatalar (5 video):** `NV_14`, `NV_590`, `V_7`, `V_743`, `V_8`.
- **Hata Karakteristiği:**
  - **Yanlış Pozitifler (FP):** Yoğun kalabalık/tribün hareketleri (`NV_14`), hızlı temas sporları (`NV_226`, `NV_559`) ve kaza/kalabalık toplanma sahneleri (`NV_590`).
  - **Yanlış Negatifler (FN):** Kısa süreli, hızlı veya kameraya göre kısmen örtülü/düşük kontrastlı kavga sahneleri (`V_7`, `V_743`, `V_8`).

![CNN-BiGRU Yanlış Sınıflandırma Örnekleri](results/error_samples.png)

---

## 7. AI Güvenlik Operasyon Merkezi (SOC / AI-VMS)
Gerçek dünya VMS/NVR literatürü (Frigate NVR, Scylla AI, Verkada Command ve çoklu kamera RTSP/SOC mimarileri) doğrultusunda tekil video yükleme yaklaşımı yerine **istisna odaklı çoklu kamera komuta merkezi** (`src/soc_engine.py`, `src/web_app.py`, `src/static/index.html`) geliştirilmiştir:
- **KOMUTA MERKEZİ (2×2 Çoklu Kamera Duvarı):** Bağımsız arka plan iş parçacıklarında çalışan 3 canlı MJPEG CCTV kanalı + 4. slot olarak tarayıcıdan tek tıkla bağlanan 30 FPS yerel webcam ve `+ RTSP / IP Kamera Ekle` desteği (`rtsp://...`). Şiddet tespit edildiğinde ilgili kamera kırmızı yanıp söner, kanıt karesi ve `.mp4` klibi kaydedilir.
- **ALARM MERKEZİ & TRİYAJ (SQLite + Human-in-the-Loop MLOps):** Tüm alarmlar kalıcı `data/soc_events.db` veritabanına `OPEN` statüsüyle kaydedilir. Operatör tek tıkla **`✓ Onayla`** (`CONFIRMED`), **`✕ Yanlış Alarm`** (`FALSE_ALARM` → kanıt klibini ve metaverisini `data/feedback/false_positives/` klasörüne kopyalar) veya **`✓ Çözüldü`** (`RESOLVED`) işaretleyebilir; olayları CSV/JSON olarak dışa aktarabilir.
- **ADLİ TARAMA (Toplu NVR Arşiv Tarayıcı):** Çoklu video/NVR kayıtlarını tek seferde GPU üzerinde tarayıp (6 klip ~8.8 sn) sadece şiddet içeren kayıtları ve saniye aralıklarını çıkarır.
- **ENTEGRASYON & AYARLAR:** Global alarm eşiği, yumuşatma, cooldown, model seçimi (`gru`/`baseline`) ve **Webhook (Discord/Slack/HTTP JSON)** anlık alarm bildirimi.

| Komuta Merkezi (2×2 Canlı Duvar) | Alarm Merkezi (SQLite Triyaj) |
| :---: | :---: |
| ![SOC Wall](results/screens/01_soc_wall.png) | ![Alarm Triage](results/screens/02_alarm_triage.png) |

| Toplu Adli Tarama (NVR Arşiv) | Entegrasyon & Webhook Ayarları |
| :---: | :---: |
| ![Forensic Batch](results/screens/03_forensic_batch.png) | ![Settings Webhook](results/screens/04_settings_webhook.png) |

---

## 8. Sınırlamalar ve Gelecek Çalışmalar
1. **Veri Seti Ölçeği ve Süre:** 2000 video ve ~5 saniyelik medyan klip süresi, uzun ve düşük aksiyonlu gerçek güvenlik kamerası kayıtlarına genelleme kapasitesini sınırlar.
2. **Yanlış Pozitif Kaynakları:** Kalabalık ve spor sahnelerindeki hızlı ani hareketler şiddetle karışabilmektedir; zor negatif (hard negative) örneklerle ince ayar bu hataları azaltabilir.
3. **Eğitim Kararlılığı:** `gru` modelinde 8. epoch'ta gözlenen doğrulama kaybı sıçraması, öğrenme oranı zamanlayıcısı (`CosineAnnealingLR`) veya gradyan kırpma (`clip_grad_norm_`) ile yumuşatılabilir.
4. **Çoklu Kamera / RTSP Desteği:** Tarayıcı webcam akışı (`CANLI İZLEME`) eklendi; gelecekte sunucu taraflı RTSP/IP güvenlik kamerası akışları ve alarm kaydı eklenebilir.

---

## 9. Yeniden Üretim Komutları
```powershell
pip install -r requirements.txt
kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset -p data/raw --unzip
python src/preprocess.py
python src/splits.py
python src/train.py --model baseline --epochs 10
python src/train.py --model gru --epochs 10
python src/evaluate.py --model baseline
python src/evaluate.py --model gru
python scripts/plot_curves.py
python scripts/error_analysis.py
python -m pytest tests -q
python src/app.py
```
