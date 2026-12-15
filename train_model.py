"""
Train the 40-tree Random Forest acoustic/vibration fault classifier
and export a compact JSON model for the web frontend (index.html).
"""
import json
import numpy as np
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

np.random.seed(42)

FS = 8000
DURATION = 1.0
N_SAMPLES = int(FS * DURATION)
FFT_SIZE = 8192
CLASSES = ["Healthy", "Rotor_Imbalance", "Shaft_Misalignment", "Bearing_Wear"]


def generate_signal(fault_type, f0=30.0):
    t = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)
    f_run = f0 + np.random.uniform(-0.5, 0.5)
    noise = np.random.normal(0, np.random.uniform(0.10, 0.22), size=t.shape)

    if fault_type == "Healthy":
        sig = (
            np.random.uniform(0.35, 0.65) * np.sin(2 * np.pi * f_run * t)
            + np.random.uniform(0.05, 0.15) * np.sin(2 * np.pi * 2 * f_run * t)
        )
    elif fault_type == "Rotor_Imbalance":
        sig = (
            np.random.uniform(1.5, 2.7) * np.sin(2 * np.pi * f_run * t)
            + np.random.uniform(0.05, 0.20) * np.sin(2 * np.pi * 2 * f_run * t)
        )
    elif fault_type == "Shaft_Misalignment":
        sig = (
            np.random.uniform(0.45, 0.85) * np.sin(2 * np.pi * f_run * t)
            + np.random.uniform(1.0, 1.9) * np.sin(2 * np.pi * 2 * f_run * t)
            + np.random.uniform(0.65, 1.45) * np.sin(2 * np.pi * 3 * f_run * t)
        )
    else:  # Bearing_Wear
        base = np.random.uniform(0.35, 0.65) * np.sin(2 * np.pi * f_run * t)
        bpfo = np.random.uniform(3.4 * f_run, 4.6 * f_run)
        carrier = np.sin(2 * np.pi * np.random.uniform(1900, 2600) * t)
        env = 0.5 * (1 + np.sin(2 * np.pi * bpfo * t))
        sig = base + np.random.uniform(0.85, 1.5) * env * carrier + np.random.normal(
            0, np.random.uniform(0.25, 0.45), size=t.shape
        )
    return (sig + noise).astype(np.float32)


def extract_features(sig, f0=30.0):
    N = len(sig)
    mean = float(np.mean(sig))
    rms = float(np.sqrt(np.mean(sig ** 2)))
    peak = float(np.max(np.abs(sig)))
    crest = peak / (rms + 1e-8)
    zcr = float(np.sum(((sig[:-1] >= 0) & (sig[1:] < 0)) | ((sig[:-1] < 0) & (sig[1:] >= 0))) / N)

    d = sig - mean
    m2 = float(np.mean(d ** 2))
    m3 = float(np.mean(d ** 3))
    m4 = float(np.mean(d ** 4))
    std = np.sqrt(m2 + 1e-12)
    skew = m3 / (std ** 3 + 1e-12)
    kurt = (m4 / (m2 ** 2 + 1e-12)) - 3.0

    padded = np.zeros(FFT_SIZE, dtype=np.float64)
    padded[:N] = sig
    mag = np.abs(rfft(padded))[: FFT_SIZE // 2] / N
    freqs = rfftfreq(FFT_SIZE, 1.0 / FS)[: FFT_SIZE // 2]

    e1x = float(np.max(mag[(freqs >= f0 - 5) & (freqs <= f0 + 5)]))
    e2x = float(np.max(mag[(freqs >= 2 * f0 - 5) & (freqs <= 2 * f0 + 5)]))
    e3x = float(np.max(mag[(freqs >= 3 * f0 - 5) & (freqs <= 3 * f0 + 5)]))
    e_high = float(np.mean(mag[(freqs >= 1500) & (freqs <= 3000)]))

    m_sum = float(np.sum(mag))
    centroid = float(np.sum(freqs * mag) / m_sum) if m_sum > 1e-12 else 0.0
    bw = float(np.sqrt(np.sum(mag * (freqs - centroid) ** 2) / m_sum)) if m_sum > 1e-12 else 0.0

    return [rms, crest, kurt, skew, e1x, e2x, e3x, e_high, centroid, bw, zcr]


def export_tree(est):
    t = est.tree_
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            vals = t.value[i][0]
            probs = (vals / np.sum(vals)).tolist()
            nodes.append([-1, [round(p, 4) for p in probs]])
        else:
            nodes.append([
                int(t.feature[i]),
                round(float(t.threshold[i]), 6),
                int(t.children_left[i]),
                int(t.children_right[i]),
            ])
    return nodes


def main():
    X, y = [], []
    for idx, fault in enumerate(CLASSES):
        for i in range(250):
            f0 = 30.0 if i % 2 == 0 else 25.0
            X.append(extract_features(generate_signal(fault, f0=f0), f0=f0))
            y.append(idx)

    X, y = np.array(X), np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    class_stats = []
    for c in range(len(CLASSES)):
        xc = X_train[y_train == c]
        class_stats.append({
            "mean": [round(float(v), 6) for v in np.mean(xc, axis=0)],
            "std": [round(float(v), 6) for v in (np.std(xc, axis=0) + 1e-6)],
        })

    payload = {
        "n_trees": len(rf.estimators_),
        "max_depth": 6,
        "train_samples": int(len(X_train)),
        "test_accuracy": round(float(acc * 100), 2),
        "importances": [round(float(v), 4) for v in rf.feature_importances_],
        "class_stats": class_stats,
        "trees": [export_tree(est) for est in rf.estimators_],
    }

    with open("rf_model.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print("Exported rf_model.json")


if __name__ == "__main__":
    main()
