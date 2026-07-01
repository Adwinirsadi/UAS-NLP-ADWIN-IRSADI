# Question Answering System — Bahasa Indonesia

Sistem Extractive Question Answering untuk teks Bahasa Indonesia menggunakan IndoBERT
yang di-fine-tune pada dataset IDK-MRC.

## Struktur Folder

```
├── src/              # Kode inti (data loader, training, evaluasi)
├── app/              # Antarmuka demo (Streamlit + Gradio)
├── notebooks/        # Jupyter Notebook eksplorasi
├── data/             # (kosong — dataset dari HuggingFace)
├── models/           # Model hasil fine-tuning
├── reports/          # Laporan PDF
├── requirements.txt  # Dependensi
└── README.md
```

## Cara Menjalankan

### 1. Install dependensi
```bash
pip install -r requirements.txt
```

### 2. Training model
```bash
python -m src.train --num_epochs 3 --batch_size 16
```

### 3. Evaluasi model
```bash
python -m src.evaluate
```

### 4. Jalankan demo Streamlit
```bash
streamlit run app/streamlit_app.py
```

### 5. Jalankan demo Gradio
```bash
python app/gradio_app.py
```

### 6. Buka notebook
```bash
jupyter notebook notebooks/uas_nlp_Question_Answering_System.ipynb
```

## Referensi

- Dataset: [IDK-MRC](https://huggingface.co/datasets/rifkiaputri/idk-mrc)
- Model: [IndoBERT QA](https://huggingface.co/rifkiaputri/indobert-base-id-finetune-idk-mrc)
- Paper: Putri & Oh (2022) — IDK-MRC: Unanswerable Questions for Indonesian MRC
