"""Pelatihan dan evaluasi: python train.py"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import load_data, spectrum


def baseline_model():
    """Metode notebook asli, tetapi scaler dan PCA hanya belajar dari data latih."""
    return make_pipeline(StandardScaler(), PCA(50, random_state=42),
                         SVC(C=1, gamma=0.01, class_weight="balanced"))


def final_model():
    return make_pipeline(StandardScaler(), SVC(C=10))


def evaluate(X, y):
    F = spectrum(X)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=42)
    model = final_model().fit(F[tr], y[tr])
    pred = model.predict(F[te])
    base_pred = baseline_model().fit(F[tr], y[tr]).predict(F[te])
    # Uji pembanding: 25% rekaman terakhir tiap kelas sebagai data uji
    late = np.zeros(len(y), bool)
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        late[idx[int(len(idx) * 0.75):]] = True
    block = final_model().fit(F[~late], y[~late])
    classes = list(model.classes_)
    return {
        "model": model, "classes": classes, "test_idx": te,
        "accuracy": accuracy_score(y[te], pred),
        "confusion": confusion_matrix(y[te], pred, labels=classes),
        "report": classification_report(y[te], pred, output_dict=True),
        "baseline_accuracy": accuracy_score(y[te], base_pred),
        "baseline_confusion": confusion_matrix(y[te], base_pred, labels=classes),
        "baseline_report": classification_report(y[te], base_pred, output_dict=True),
        "block_accuracy": accuracy_score(y[late], block.predict(F[late])),
    }


if __name__ == "__main__":
    r = evaluate(*load_data())
    print(f"Metode awal: {r['baseline_accuracy']:.2%}")
    print(f"Model baru : {r['accuracy']:.2%} (split berurutan {r['block_accuracy']:.2%})")
    for key in ("baseline_report", "report"):
        print(key, {c: round(r[key][c]["recall"], 3) for c in r["classes"]})
    for key in ("baseline_confusion", "confusion"):
        print(key, r["classes"], r[key].tolist())
