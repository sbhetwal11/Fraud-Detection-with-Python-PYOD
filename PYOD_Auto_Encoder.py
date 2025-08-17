# Install libraries (Colab)
!pip install -q "pyod>=1.1.0" scikit-learn matplotlib tensorflow

# Imports 
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, f1_score, confusion_matrix, classification_report
)
from pyod.models.auto_encoder import AutoEncoder

# Load data 
df = pd.read_csv("creditcard.csv")
assert "Class" in df.columns, "Dataset must contain a 'Class' column (0=legit, 1=fraud)."
X = df.drop(columns=["Class", "Time"], errors="ignore")
y = df["Class"].astype(int)

# Split 
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.20, stratify=y_train_val, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# Train AutoEncoder (epoch_num instead of epochs) 
model = AutoEncoder(
    hidden_neuron_list=[64, 32, 32, 64],
    epoch_num=30,
    batch_size=512,
    contamination=0.0017,
    lr=1e-3,
    optimizer_name='adam',
    preprocessing=True,
    verbose=1,
    dropout_rate=0.0,
    batch_norm=True,
    random_state=42
)
model.fit(X_train_s)

#  Tune threshold on validation 
val_scores = model.decision_function(X_val_s)
prec, rec, ths = precision_recall_curve(y_val, val_scores)
if len(ths) > 0:
    f1s = [f1_score(y_val, (val_scores >= t).astype(int), zero_division=0) for t in ths]
    best_th = float(ths[int(np.argmax(f1s))])
else:
    best_th = float(model.threshold_)
print(f"[INFO] Tuned validation threshold = {best_th:.6f}")

#  Evaluate on test 
test_scores = model.decision_function(X_test_s)
y_pred = (test_scores >= best_th).astype(int)
roc_auc = roc_auc_score(y_test, test_scores)
ap      = average_precision_score(y_test, test_scores)
f1      = f1_score(y_test, y_pred, zero_division=0)
cm      = confusion_matrix(y_test, y_pred)

print("\n=== Test Metrics ===")
print(f"ROC AUC:            {roc_auc:.4f}")
print(f"Average Precision:  {ap:.4f}")
print(f"F1 (best threshold):{f1:.4f}")
print("Confusion Matrix [tn fp; fn tp]:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4, zero_division=0))

#  Plots 
fpr, tpr, _ = roc_curve(y_test, test_scores)
plt.figure(); plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}"); plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve - PyOD AutoEncoder")
plt.legend(loc="lower right"); plt.show()

plt.figure(); plt.plot(rec, prec, label=f"AP={ap:.4f}")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision–Recall Curve - PyOD AutoEncoder")
plt.legend(loc="lower left"); plt.show()

# Save summary 
summary = {
    "roc_auc": float(roc_auc),
    "average_precision": float(ap),
    "f1_at_threshold": float(f1),
    "threshold": float(best_th),
    "confusion_matrix": cm.tolist()
}
with open("results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved: results_summary.json")
