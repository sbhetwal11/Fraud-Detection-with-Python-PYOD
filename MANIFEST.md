# Manifest

This project trains a fraud detection model using a PyOD AutoEncoder on the Kaggle **Credit Card Fraud Detection** dataset (`creditcard.csv`).

## Files
- `fraud_autoencoder_pyod.py` — main training & evaluation script (same logic as the Colab cell).
- `requirements.txt` — Python dependencies used.
- `results_summary.json` — saved after running; contains ROC AUC, Average Precision, F1, tuned threshold, and confusion matrix.
- `roc_curve.png` — ROC curve (optional: save from the notebook if needed).
- `pr_curve.png` — Precision–Recall curve (optional: save from the notebook if needed).

## How to Run (Google Colab - easiest)
1. Upload `creditcard.csv` (from Kaggle) to the Colab Files pane.
2. Install deps:
3. Run `fraud_autoencoder_pyod.py`, or paste its contents into a Colab cell and run.
4. After training, collect metrics in the console and plots for screenshots. `results_summary.json` will be created.

## How to Run Locally (VS Code / Terminal)
1. `python -m venv venv`  
- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`
2. `pip install -r requirements.txt`
3. Place `creditcard.csv` next to the script (or use `--data_path`).
4. `python fraud_autoencoder_pyod.py --data_path creditcard.csv`

## Notes
- The model is unsupervised: higher reconstruction error -- more anomalous.
- We tune the decision threshold on a validation split to maximize F1.
- Fraud rate in the dataset is ~0.17% (`contamination≈0.0017`).

