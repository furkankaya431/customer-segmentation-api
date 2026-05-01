import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
MODEL_PATH = BASE_DIR / "model" / "kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "model" / "scaler.pkl"
SEGMENT_NAMES_PATH = BASE_DIR / "model" / "segment_names.json"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]


SEGMENT_NAME_CANDIDATES = {
    "low_income_low_spending": "Budget Conscious",
    "medium_income_medium_spending": "Balanced Customers",
    "high_income_high_spending": "Premium Loyalists",
    "high_income_low_spending": "Careful Affluent",
    "low_income_high_spending": "Impulse Shoppers",
}


def assign_segment_names(centers: list[list[float]]) -> dict[str, str]:
    sorted_income = sorted(center[0] for center in centers)
    sorted_spending = sorted(center[1] for center in centers)
    low_income_threshold = sorted_income[1]
    high_income_threshold = sorted_income[-2]
    low_spending_threshold = sorted_spending[1]
    high_spending_threshold = sorted_spending[-2]

    assigned: dict[str, str] = {}
    for index, center in enumerate(centers):
        income, spending = center
        if income <= low_income_threshold and spending <= low_spending_threshold:
            assigned[str(index)] = SEGMENT_NAME_CANDIDATES["low_income_low_spending"]
        elif income >= high_income_threshold and spending >= high_spending_threshold:
            assigned[str(index)] = SEGMENT_NAME_CANDIDATES["high_income_high_spending"]
        elif income >= high_income_threshold and spending <= low_spending_threshold:
            assigned[str(index)] = SEGMENT_NAME_CANDIDATES["high_income_low_spending"]
        elif income <= low_income_threshold and spending >= high_spending_threshold:
            assigned[str(index)] = SEGMENT_NAME_CANDIDATES["low_income_high_spending"]
        else:
            assigned[str(index)] = SEGMENT_NAME_CANDIDATES["medium_income_medium_spending"]
    return assigned


def _next_model_version() -> int:
    existing = sorted((BASE_DIR / "model").glob("model_v*.pkl"))
    versions = []
    for model_file in existing:
        stem = model_file.stem
        if stem.startswith("model_v"):
            suffix = stem.replace("model_v", "")
            if suffix.isdigit():
                versions.append(int(suffix))
    return (max(versions) + 1) if versions else 1


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    features = data[FEATURES]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    model.fit(scaled_features)

    data["Segment"] = model.labels_
    data.to_csv(DATA_PATH, index=False)

    centers = scaler.inverse_transform(model.cluster_centers_).tolist()
    segment_names = assign_segment_names(centers)
    silhouette = float(silhouette_score(scaled_features, model.labels_))
    inertia = float(model.inertia_)
    model_version = _next_model_version()
    versioned_model_path = BASE_DIR / "model" / f"model_v{model_version}.pkl"

    joblib.dump(model, versioned_model_path)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with SEGMENT_NAMES_PATH.open("w", encoding="utf-8") as file:
        json.dump(segment_names, file, indent=2)

    metadata = {
        "active_version": model_version,
        "active_model_file": versioned_model_path.name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {
            "inertia": inertia,
            "silhouette_score": silhouette,
        },
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


if __name__ == "__main__":
    main()