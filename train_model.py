from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).resolve().parent / "winequality-red.csv"
MODEL_PATH = Path(__file__).resolve().parent / "wine_quality_model.joblib"
TARGET_COLUMN = "quality"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset bulunamadı: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset içinde '{TARGET_COLUMN}' hedef sütunu bulunamadı.")

    features = data.drop(columns=[TARGET_COLUMN])
    target = data[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(f"Satır sayısı: {len(data)}")
    print(f"Özellik sayısı: {features.shape[1]}")
    print(f"Doğruluk (accuracy): {accuracy_score(y_test, predictions):.3f}")
    print("\nSınıflandırma raporu:")
    print(classification_report(y_test, predictions, zero_division=0))

    joblib.dump(
        {"model": model, "features": list(features.columns)},
        MODEL_PATH,
    )
    print(f"Model kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    main()
