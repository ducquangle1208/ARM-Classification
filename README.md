# CARD Resistance Mechanism Classification

Project khung cho bài toán phân loại cơ chế kháng kháng sinh từ dữ liệu CARD protein FASTA.

## Cau truc

```text
data/
  aro_categories_index.tsv
  protein_fasta_protein_homolog_model.fasta
  processed/
  splits/
src/
  card_data.py
  labels.py
  pipeline.py
scripts/
  prepare_dataset.py
  train.py
  evaluate.py
api/
  app.py
models/
results/
```

## Chay pipeline

```powershell
.\.venv\Scripts\python.exe scripts\prepare_dataset.py
.\.venv\Scripts\python.exe scripts\train.py
.\.venv\Scripts\python.exe scripts\evaluate.py
```

## Chay API demo

```powershell
.\.venv\Scripts\uvicorn.exe api.app:app --reload
```

API mac dinh doc model tu `models/best_model.joblib`.

## Ghi chu ve nhan

Khung mac dinh phan loai theo `Resistance Mechanism`, gom:

- `antibiotic_inactivation`
- `antibiotic_efflux`
- `target_modification`

Nhom `target_modification` gop `antibiotic target alteration`, `antibiotic target protection`, va `antibiotic target replacement`.
