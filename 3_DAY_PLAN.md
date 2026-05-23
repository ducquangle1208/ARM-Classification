# 3-Day Project Plan: Antibiotic Resistance Mechanism Classification

**Project Goal:** Build a machine learning model to classify DNA/protein FASTA sequences into 4 antibiotic resistance mechanism categories.

---

## Day 1 (2026-05-23): Data Collection & Preprocessing

### Morning (4 hours)
- [ ] Download CARD database data
  - Access CARD (Comprehensive Antibiotic Resistance Database)
  - Extract sequences for 4 target categories:
    - Beta-lactam resistance
    - Efflux pump
    - Target alteration
    - Enzymatic inactivation
  - Target: 400-700 gene sequences total (~100-175 per class)

### Afternoon (4 hours)
- [ ] Data preprocessing
  - Remove duplicate sequences
  - Remove sequences that are too short
  - Standardize FASTA format
  - Remove invalid characters
  - Assign labels to each sequence
- [ ] Create train/validation/test split (70%/15%/15%)
- [ ] Save processed dataset

### Deliverables
- `data/raw/` - Raw FASTA files from CARD
- `data/processed/dataset.csv` - Cleaned and labeled dataset
- `data/splits/` - Train/Val/Test split files
- `scripts/data_collection.py` - Data download script
- `scripts/preprocessing.py` - Preprocessing pipeline

---

## Day 2 (2026-05-24): Feature Engineering & Model Training

### Morning (4 hours)
- [ ] Feature extraction implementation
  - k-mer frequency features (k=3, 4, 5)
  - Sequence length features
  - Amino acid composition (for protein sequences)
  - Nucleotide composition (for DNA sequences)
- [ ] Feature normalization/standardization
- [ ] Save feature extraction pipeline

### Afternoon (4 hours)
- [ ] Model training
  - Train Logistic Regression (baseline)
  - Train Random Forest
  - Train SVM
- [ ] Hyperparameter tuning with validation set
- [ ] Model comparison and selection

### Deliverables
- `src/features.py` - Feature extraction module
- `src/models.py` - Model definitions
- `scripts/train.py` - Training script
- `models/` - Saved trained models
- `results/metrics.json` - Model performance metrics

---

## Day 3 (2026-05-25): Evaluation & Deployment

### Morning (4 hours)
- [ ] Model evaluation on test set
  - Calculate Accuracy
  - Calculate Macro F1-score
  - Generate Confusion Matrix
  - Error analysis (misclassified samples)
- [ ] Generate visualizations
  - Confusion matrix heatmap
  - Feature importance plot
  - ROC curves (if applicable)
- [ ] Write results documentation

### Afternoon (4 hours)
- [ ] Build REST API with Flask
  - Endpoint: POST /predict (accept FASTA file)
  - Endpoint: GET /health
  - Return prediction with confidence scores
- [ ] Build simple web interface
  - Upload FASTA file
  - Display classification results
  - Show confidence for each class
- [ ] Testing and documentation

### Deliverables
- `src/evaluate.py` - Evaluation script
- `src/api.py` - Flask API
- `templates/index.html` - Web interface
- `static/` - CSS/JS files
- `results/confusion_matrix.png` - Evaluation plots
- `results/evaluation_report.md` - Analysis report
- `README.md` - Project documentation
- `requirements.txt` - Dependencies

---

## Expected Results

| Metric | Target |
|--------|--------|
| Accuracy | > 75% |
| Macro F1-score | > 0.80 |
| Per-class F1 | > 0.75 |

---

## Tech Stack

- **Python 3.9+**
- **Libraries:** scikit-learn, pandas, numpy, matplotlib, seaborn
- **API:** Flask
- **Data Source:** CARD (https://card.mcmaster.ca)

---

## Project Structure

```
CARD/
├── data/
│   ├── raw/           # Raw FASTA files
│   ├── processed/     # Cleaned dataset
│   └── splits/        # Train/Val/Test splits
├── src/
│   ├── features.py    # Feature extraction
│   ├── models.py      # Model definitions
│   ├── evaluate.py    # Evaluation functions
│   └── api.py         # Flask API
├── scripts/
│   ├── data_collection.py
│   ├── preprocessing.py
│   └── train.py
├── models/            # Saved models
├── results/           # Evaluation results
├── templates/         # HTML templates
├── static/            # CSS/JS files
├── notebook/          # Jupyter notebooks for exploration
├── README.md
└── requirements.txt
```
