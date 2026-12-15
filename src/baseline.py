import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Пути
DATA_PATH = "data/raw/exit_interviews_finale.csv"
REPORTS_DIR = "reports"
BASELINE_JSON = os.path.join(REPORTS_DIR, "baseline.json")
CONFUSION_PNG = os.path.join(REPORTS_DIR, "baseline_confusion_matrix.png")

RANDOM_STATE = 42

def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # 1. Загрузка
    df = pd.read_csv(DATA_PATH)
    print(f"Загружено: {df.shape}")
    print(df["label"].value_counts())

    X = np.array(df["text"].tolist(), dtype=object)
    y = np.array(df["label"].tolist(), dtype=object)
    # 2. Сплит 70/15/15 (стратифицированно)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 3. Baseline: TF-IDF + LogisticRegression
    baseline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    baseline.fit(X_train, y_train)

    # 4. Оценка на val и test
    y_val_pred = baseline.predict(X_val)
    y_test_pred = baseline.predict(X_test)

    val_f1 = f1_score(y_val, y_val_pred, average="macro")
    test_f1 = f1_score(y_test, y_test_pred, average="macro")
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred, average="macro")
    test_rec = recall_score(y_test, y_test_pred, average="macro")

    print(f"\n=== Baseline ===")
    print(f"Val F1-macro:  {val_f1:.4f}")
    print(f"Test F1-macro: {test_f1:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Precision (macro): {test_prec:.4f}")
    print(f"Test Recall (macro):    {test_rec:.4f}")

    print("\nClassification report (test):")
    print(classification_report(y_test, y_test_pred))

    # 5. Сохранение метрик в JSON
    metrics = {
        "model": "TF-IDF + LogisticRegression",
        "val_f1_macro": round(val_f1, 4),
        "test_f1_macro": round(test_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision_macro": round(test_prec, 4),
        "test_recall_macro": round(test_rec, 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "random_state": RANDOM_STATE,
    }
    with open(BASELINE_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nМетрики сохранены в {BASELINE_JSON}")

    # 6. Confusion matrix
    labels = sorted(np.unique(y))
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion matrix: baseline (TF-IDF + LogReg), test")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(CONFUSION_PNG, dpi=150)
    plt.close()
    print(f"Confusion matrix сохранена в {CONFUSION_PNG}")

if __name__ == "__main__":
    main()