import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from app.config import CUSTOMERS_PATH, METADATA_PATH, MODEL_DIR, MODEL_PATH, SCALER_PATH, SEGMENT_NAMES_PATH


REQUIRED_COLUMNS = ["Annual Income (k$)", "Spending Score (1-100)"]


def _load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _resolve_active_model_path() -> Path:
    metadata = _load_metadata()
    model_file = metadata.get("active_model_file")
    if isinstance(model_file, str):
        candidate = MODEL_DIR / model_file
        if candidate.exists():
            return candidate
    return MODEL_PATH


def _artifacts_ready() -> bool:
    return _resolve_active_model_path().exists() and SCALER_PATH.exists() and SEGMENT_NAMES_PATH.exists()


def _load_assets() -> tuple:
    model_path = _resolve_active_model_path()
    if not model_path.exists() or not SCALER_PATH.exists() or not SEGMENT_NAMES_PATH.exists():
        raise FileNotFoundError("Model artifacts are missing. Run model/train.py first.")

    model = joblib.load(model_path)
    scaler = joblib.load(SCALER_PATH)
    with SEGMENT_NAMES_PATH.open("r", encoding="utf-8") as file:
        segment_names = json.load(file)
    customers = pd.read_csv(CUSTOMERS_PATH)
    return model, scaler, segment_names, customers


def _validate_payload(payload: dict) -> tuple[float, float]:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")

    annual_income = payload.get("annual_income")
    spending_score = payload.get("spending_score")

    if annual_income is None or spending_score is None:
        raise ValueError("annual_income and spending_score are required.")

    try:
        annual_income = float(annual_income)
        spending_score = float(spending_score)
    except (TypeError, ValueError) as error:
        raise ValueError("annual_income and spending_score must be numeric.") from error

    if annual_income < 0:
        raise ValueError("annual_income must be greater than or equal to 0.")

    if not 0 <= spending_score <= 100:
        raise ValueError("spending_score must be between 0 and 100.")

    return annual_income, spending_score


def _predict_single(model, scaler, segment_names: dict, annual_income: float, spending_score: float) -> dict:
    features = pd.DataFrame(
        [[annual_income, spending_score]],
        columns=REQUIRED_COLUMNS,
    )
    scaled_features = scaler.transform(features)
    segment = int(model.predict(scaled_features)[0])
    center = scaler.inverse_transform([model.cluster_centers_[segment]])[0]

    return {
        "segment": segment,
        "segment_name": segment_names[str(segment)],
        "cluster_center": {
            "annual_income": round(float(center[0]), 2),
            "spending_score": round(float(center[1]), 2),
        },
    }


def register_routes(app: Flask) -> None:
    @app.get("/health")
    def health() -> tuple:
        """
        Health check
        ---
        responses:
          200:
            description: Service status and artifact availability
            schema:
              type: object
              properties:
                status:
                  type: string
                artifacts_ready:
                  type: boolean
        """
        return jsonify({"status": "ok", "artifacts_ready": _artifacts_ready()}), 200

    @app.get("/segments")
    def segments() -> tuple:
        """
        Segment summary
        ---
        responses:
          200:
            description: Segment list with cluster centers
            schema:
              type: object
              properties:
                segments:
                  type: array
                  items:
                    type: object
                    properties:
                      segment:
                        type: integer
                      segment_name:
                        type: string
                      customer_count:
                        type: integer
                      cluster_center:
                        type: object
                        properties:
                          annual_income:
                            type: number
                          spending_score:
                            type: number
          500:
            description: Missing model artifacts
        """
        model, scaler, segment_names, customers = _load_assets()

        segment_counts = customers["Segment"].value_counts().sort_index().to_dict()
        summary = []
        for segment_id in sorted(segment_counts):
            center = scaler.inverse_transform([model.cluster_centers_[segment_id]])[0]
            summary.append(
                {
                    "segment": int(segment_id),
                    "segment_name": segment_names[str(segment_id)],
                    "customer_count": int(segment_counts[segment_id]),
                    "cluster_center": {
                        "annual_income": round(float(center[0]), 2),
                        "spending_score": round(float(center[1]), 2),
                    },
                }
            )

        return jsonify({"segments": summary}), 200

    @app.get("/customers")
    def customers() -> tuple:
        """
        Customer list with optional filters
        ---
        parameters:
          - name: segment
            in: query
            type: integer
            required: false
          - name: min_income
            in: query
            type: number
            required: false
          - name: max_income
            in: query
            type: number
            required: false
        responses:
          200:
            description: Filtered customers
            schema:
              type: object
              properties:
                count:
                  type: integer
                customers:
                  type: array
                  items:
                    type: object
          400:
            description: Invalid query parameter
        """
        _, _, segment_names, customer_data = _load_assets()
        filtered = customer_data.copy()

        segment = request.args.get("segment")
        min_income = request.args.get("min_income")
        max_income = request.args.get("max_income")

        if segment is not None:
            try:
                segment_id = int(segment)
            except ValueError as error:
                return jsonify({"error": "segment must be an integer."}), 400
            filtered = filtered[filtered["Segment"] == segment_id]

        if min_income is not None:
            try:
                min_income_value = float(min_income)
            except ValueError:
                return jsonify({"error": "min_income must be numeric."}), 400
            filtered = filtered[filtered["Annual Income (k$)"] >= min_income_value]

        if max_income is not None:
            try:
                max_income_value = float(max_income)
            except ValueError:
                return jsonify({"error": "max_income must be numeric."}), 400
            filtered = filtered[filtered["Annual Income (k$)"] <= max_income_value]

        records = []
        for record in filtered.to_dict(orient="records"):
            record["segment_name"] = segment_names[str(record["Segment"])]
            records.append(record)

        return jsonify({"count": len(records), "customers": records}), 200

    @app.post("/predict")
    def predict() -> tuple:
        """
        Single customer segment prediction
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required:
                - annual_income
                - spending_score
              properties:
                annual_income:
                  type: number
                spending_score:
                  type: number
        responses:
          200:
            description: Predicted segment
            schema:
              type: object
              properties:
                segment:
                  type: integer
                segment_name:
                  type: string
                cluster_center:
                  type: object
                  properties:
                    annual_income:
                      type: number
                    spending_score:
                      type: number
          400:
            description: Validation error
        """
        try:
            model, scaler, segment_names, _ = _load_assets()
            annual_income, spending_score = _validate_payload(request.get_json(silent=True))
            result = _predict_single(model, scaler, segment_names, annual_income, spending_score)
            return jsonify(result), 200
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 500

    @app.post("/predict/batch")
    def predict_batch() -> tuple:
        """
        Batch customer segment prediction
        ---
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required:
                - customers
              properties:
                customers:
                  type: array
                  items:
                    type: object
                    required:
                      - annual_income
                      - spending_score
                    properties:
                      annual_income:
                        type: number
                      spending_score:
                        type: number
        responses:
          200:
            description: Batch prediction results
            schema:
              type: object
              properties:
                count:
                  type: integer
                predictions:
                  type: array
                  items:
                    type: object
          400:
            description: Validation error
        """
        try:
            model, scaler, segment_names, _ = _load_assets()
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or not isinstance(payload.get("customers"), list):
                raise ValueError("Payload must include a customers list.")

            predictions = []
            for customer in payload["customers"]:
                annual_income, spending_score = _validate_payload(customer)
                predictions.append(
                    {
                        "input": {
                            "annual_income": annual_income,
                            "spending_score": spending_score,
                        },
                        "prediction": _predict_single(
                            model,
                            scaler,
                            segment_names,
                            annual_income,
                            spending_score,
                        ),
                    }
                )

            return jsonify({"predictions": predictions, "count": len(predictions)}), 200
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 500

    @app.get("/model/info")
    def model_info() -> tuple:
        """
        Active model metadata
        ---
        responses:
          200:
            description: Active model version and metrics
            schema:
              type: object
              properties:
                active_version:
                  type: integer
                active_model_file:
                  type: string
                trained_at:
                  type: string
                metrics:
                  type: object
                  properties:
                    inertia:
                      type: number
                    silhouette_score:
                      type: number
          500:
            description: Metadata file missing
        """
        metadata = _load_metadata()
        if not metadata:
            return jsonify({"error": "Model metadata not found. Run model/train.py first."}), 500
        return jsonify(metadata), 200