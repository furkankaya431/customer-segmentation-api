from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
SEGMENT_NAMES_PATH = MODEL_DIR / "segment_names.json"
METADATA_PATH = MODEL_DIR / "metadata.json"
CUSTOMERS_PATH = DATA_DIR / "Mall_Customers.csv"