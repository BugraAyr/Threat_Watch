# ILERLEME
PY = C:\Users\bugra\orkestra\dl-proje\.venv\Scripts\python.exe

- [ENGEL] Ağ çok yavaş (~60 kB/s): Kaggle indirmesi 3.58 GB için ~16 saat; pip install (gradio, opencv-python, scikit-learn, matplotlib, pytest) ağ hatasıyla düştü.
- [bitti] src/common.py (ortak ön işleme), src/models.py (baseline + CNN-GRU), src/preprocess.py (video bazında atlanabilir önbellek, .fail sayımı)
- [sıradaki] paketleri kur; veri indir; preprocess; splits.py; train.py (--resume, epoch checkpoint); evaluate.py; app.py; testler; README
Devam: pip install gradio opencv-python scikit-learn matplotlib pytest ;
  kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset -p data/raw --unzip ;
  python src/preprocess.py
