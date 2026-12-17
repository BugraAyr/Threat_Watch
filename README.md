# THREAT WATCH — Gerçek Zamanlı Video ve Kamera Şiddet Tespiti

Derin öğrenme tabanlı video şiddet/tehdit tespit projesi ve canlı izleme web uygulaması.
ImageNet ön eğitimli **MobileNetV3-Large** özellik çıkarıcısı üzerine kurulu zamansal **Çift Yönlü GRU (CNN-BiGRU)** modeliyle 300 videoluk test kümesinde **%97.7 doğruluk** ve **0.9957 ROC-AUC** elde eder.

> Detaylı deneysel analiz, eğitim eğrileri ve hata analizi için: **[RAPOR.md](RAPOR.md)**

---

## Uygulama Önizlemesi

| Canlı İzleme (Webcam · Public MOBESE · IP Kamera) | Video Dosyası Tarama (Tıklanabilir Zaman Çizelgesi) |
| :---: | :---: |
| ![Canlı İzle](results/screens/01_live_home.png) | ![Video Tara](results/screens/02_video_scan.png) |

### Öne Çıkan Özellikler
- **📷 Kendi Kameranı Bağla (Webcam):** Bilgisayar veya USB kamerayı tek tıkla 30 FPS canlı izler; arka planda GPU çıkarımı yapar.
- **🖥 Canlı MOBESE / Sekme İzle:** Tarayıcıda açık herhangi bir public canlı şehir kamerasını (İBB İstanbul'u Seyret, YouTube Live şehir kameraları vb.) ekran/sekme yakalama (`getDisplayMedia`) ile gerçek zamanlı analiz eder.
- **📡 IP Kamera / Telefon:** Yerel ağdaki `rtsp://` IP kameralarını veya telefon IP Webcam (`http://...`) yayınlarını doğrudan bağlar.
- **🎬 Video Dosyası Tarama:** `.mp4`, `.webm`, `.avi` videolarını tek geçişte çözer; video oynarken canlı alarm çerçevesi ve tıklanabilir zaman çizelgesi sunar.
- **🎥 Otomatik Olay Kaydı:** Yalnızca gerçek eşik aşımında son 5 saniyelik `.mp4` klibini ve anlık görüntüyü kaydeder.

---

## Veri Seti ve Modeller

- **Veri Seti:** Kaggle [`mohamedmustafa/real-life-violence-situations-dataset`](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) — 2000 video (`1000 Violence`, `1000 NonViolence`, medyan süre `5.0 sn`, `0` hatalı dosya).
- **Bölme:** Video bazında sınıf dengeli, veri sızıntısız, sabit tohumlu (`SEED=42`) ayrım — **1400 eğitim / 300 doğrulama / 300 test**.
- **Ön İşleme:** Video başına eşit aralıklı `16` kare (`128×128` önbellek → `112×112` kırpma + ImageNet normalizasyonu).
- **Karşılaştırılan Modeller:**
  - `baseline` (`MeanPoolModel`): MobileNetV3-Large + zaman ortalaması (~2.97M parametre)
  - `gru` (`CnnGru`): MobileNetV3-Large + Çift Yönlü GRU (`hidden=256`, ~4.84M parametre)

---

## Test Kümesi Sonuçları (`n = 300`, eşik `0.50`)

| Model | Accuracy | Precision | Recall | F1-Skoru | ROC-AUC | Hata (300'de) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (MeanPool) | %96.0 | %96.0 | %96.0 | %96.0 | 0.9865 | 12 (6 FP, 6 FN) |
| **`gru` (CNN-BiGRU)** | **%97.7** | **%97.4** | **%98.0** | **%97.7** | **0.9957** | **7 (4 FP, 3 FN)** |

![Model Karşılaştırması](results/model_comparison.png)
![Eğitim Eğrileri](results/curves.png)

---

## Hızlı Başlangıç

### 1. Kurulum
```powershell
pip install -r requirements.txt
```

### 2. Canlı Web Uygulamasını Başlat
```powershell
python src/web_app.py --host 127.0.0.1 --port 7865
```
Tarayıcıda **`http://127.0.0.1:7865`** adresini açın.
*(Not: Eğitilmiş model dosyası `results/gru/best.pt` veya `results/baseline/best.pt` konumunda bulunmalıdır; yoksa uygulama rastgele tahmin üretmez, uyarı verir.)*

---

## Eğitimi ve Değerlendirmeyi Yeniden Üretme

```powershell
# 1. Veri setini indir
kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset -p data/raw --unzip

# 2. 16 karelik önbellek çıkar (data/cache/<Sınıf>/<video>.npy)
python src/preprocess.py

# 3. Video bazında 70/15/15 bölme (data/splits.json)
python src/splits.py

# 4. Modelleri eğit (yarım kalırsa --resume eklenebilir)
python src/train.py --model baseline --epochs 10
python src/train.py --model gru --epochs 10

# 5. Test kümesinde değerlendir ve grafikleri üret
python src/evaluate.py --model baseline
python src/evaluate.py --model gru
python scripts/plot_curves.py
python scripts/error_analysis.py
```

---

## Testler
```powershell
python -m pytest tests -q
```
Bölme sızıntı kontrolü, model giriş/çıkış şekilleri, eğitim/resume duman testi, `.webm` sıralı video çözme yedeği, değerlendirme, canlı akış tamponu ve FastAPI endpoint testleri dahil **16 otomatik test** bulunur.

---

## Proje Yapısı
```text
├── src/
│   ├── common.py          # Ortak ön işleme, sıralı video çözme (mp4/webm/avi)
│   ├── models.py          # MobileNetV3-Large + MeanPool (baseline) ve BiGRU (gru)
│   ├── preprocess.py      # 16 karelik önbellek çıkarıcı
│   ├── splits.py          # Video bazında dengeli 70/15/15 bölme
│   ├── train.py           # AMP destekli eğitim, epoch checkpoint ve --resume
│   ├── evaluate.py        # Test metrikleri, karışıklık matrisi ve ROC
│   ├── soc_engine.py      # Arka plan kamera akışı, SQLite olay kaydı, klip yazıcı
│   ├── web_app.py         # Ana FastAPI sunucusu (canlı akış, video tarama, olaylar)
│   ├── static/index.html  # Canlı izleme ve video tarama web arayüzü
│   └── app.py             # Alternatif Gradio arayüzü
├── scripts/
│   ├── plot_curves.py     # Eğitim/doğrulama kayıp ve doğruluk eğrileri
│   └── error_analysis.py  # Test kümesi hata analizi ve karşılaştırma grafikleri
├── results/               # Metrikler, grafikler ve ekran görüntüleri
├── tests/                 # Otomatik test paketi (pytest)
├── RAPOR.md               # Detaylı dönem projesi raporu
└── requirements.txt       # Python bağımlılıkları
```

---

*Not: Arayüz teması özgündür; herhangi bir yapımın logosu, adı ya da görseli kullanılmaz.*
