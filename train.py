from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from model import extract_features

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def make_demo_cube(label, rng, h=18, w=18, bands=24):
    # Synthetic signatures are ONLY for testing the software pipeline.
    # They are not real crop measurements and cannot validate disease detection.
    x = np.linspace(0, 1, bands)
    if label == "Healthy":
        signature = 0.25 + 0.22*np.exp(-((x-0.72)/0.20)**2) - 0.08*np.exp(-((x-0.48)/0.10)**2)
    elif label == "Early Stress (demo class)":
        signature = 0.22 + 0.16*np.exp(-((x-0.68)/0.24)**2) - 0.03*np.exp(-((x-0.45)/0.15)**2)
    else:
        signature = 0.18 + 0.11*np.exp(-((x-0.60)/0.28)**2)
    cube = np.tile(signature, (h, w, 1))
    cube += rng.normal(0, 0.025, cube.shape)
    return np.clip(cube, 0, 1).astype(np.float32)

def main():
    rng = np.random.default_rng(42)
    labels = ["Healthy", "Early Stress (demo class)", "Possible Disease (demo class)"]
    X, y = [], []
    for label in labels:
        for _ in range(180):
            cube = make_demo_cube(label, rng)
            X.append(extract_features(cube))
            y.append(label)
    X = np.asarray(X)
    y = np.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    print("DEMO DATA ONLY — these scores do not represent real-world disease accuracy.")
    print("Accuracy:", round(accuracy_score(y_test, pred), 3))
    print(classification_report(y_test, pred))
    joblib.dump(clf, MODEL_DIR / "terraspectra_model.joblib")
    print("Saved model to models/terraspectra_model.joblib")

if __name__ == "__main__":
    main()
