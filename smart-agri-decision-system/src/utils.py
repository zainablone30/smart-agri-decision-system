import os
from collections import namedtuple
import numpy as np
import joblib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

CROP_NAMES = [
    "apple",
    "banana",
    "blackgram",
    "chickpea",
    "coconut",
    "coffee",
    "cotton",
    "grapes",
    "jute",
    "kidneybeans",
    "lentil",
    "maize",
    "mango",
    "mothbeans",
    "mungbean",
    "muskmelon",
    "orange",
    "papaya",
    "pigeonpeas",
    "pomegranate",
    "rice",
    "watermelon",
]

ModelBundle = namedtuple(
    "ModelBundle",
    [
        "scaler",
        "encoder",
        "dt_model",
        "kmeans",
        "lr_model",
        "cluster_labels",
        "residual_std",
    ],
)


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "src"), exist_ok=True)


def get_crop_names():
    return CROP_NAMES.copy()


def get_agronomic_guidance(cluster_id, zone_label):
    label = zone_label.lower()
    if "high-nitrogen" in label:
        return (
            "Nitrogen is abundant in this zone; reduce N-heavy fertilizer and balance with P and K. "
            "Rotate with legumes or cover crops to stabilize soil nutrients and limit leaching."
        )
    if "high-phosphorus" in label:
        return (
            "Phosphorus levels are elevated; prioritize potassium and organic matter additions. "
            "Use soil moisture management to prevent nutrient runoff in this zone."
        )
    if "high-potassium" in label:
        return (
            "Potassium is dominant; adjust fertilizer to boost N and P for balanced uptake. "
            "Consider a short-cycle crop rotation to rebalance nutrient ratios."
        )
    if "low-pH" in label:
        return (
            "Soils are acidic; apply lime or organic amendments to raise pH gradually. "
            "Select acid-tolerant crops while pH correction is underway."
        )
    if "high-pH" in label:
        return (
            "Soils are alkaline; use sulfur-based amendments and avoid over-liming. "
            "Focus on micronutrient availability and organic matter retention."
        )
    return (
        "Soil nutrients appear balanced; maintain steady fertilization and organic inputs. "
        "Monitor seasonal moisture trends to preserve long-term soil health."
    )


def format_metrics_table(metrics_dict):
    lines = []
    width = max(len(k) for k in metrics_dict.keys())
    for key, value in metrics_dict.items():
        lines.append(f"{key.ljust(width)} : {value}")
    return "\n".join(lines)


def predict_single(
    n,
    p,
    k,
    temp,
    humidity,
    ph,
    rainfall,
    scaler,
    dt_model,
    kmeans,
    lr_model,
    encoder,
    cluster_labels,
    residual_std,
):
    features = np.array([[n, p, k, temp, humidity, ph, rainfall]], dtype=float)
    scaled = scaler.transform(features)
    pred_class = int(dt_model.predict(scaled)[0])
    proba = dt_model.predict_proba(scaled)[0]
    confidence = float(np.max(proba))
    crop = encoder.inverse_transform([pred_class])[0]

    soil_features = np.array([[n, p, k, ph]], dtype=float)
    cluster_id = int(kmeans.predict(soil_features)[0])
    zone_label = cluster_labels[cluster_id] if cluster_id < len(cluster_labels) else f"Zone {cluster_id}"
    guidance = get_agronomic_guidance(cluster_id, zone_label)

    yield_pred = float(lr_model.predict(features)[0])
    interval = 1.96 * float(residual_std)
    yield_lower = yield_pred - interval
    yield_upper = yield_pred + interval

    return {
        "crop": crop,
        "confidence": confidence,
        "cluster_id": cluster_id,
        "zone_label": zone_label,
        "guidance": guidance,
        "yield_pred": yield_pred,
        "yield_lower": yield_lower,
        "yield_upper": yield_upper,
    }


def load_all_models():
    required_files = [
        "scaler.joblib",
        "label_encoder.joblib",
        "decision_tree.joblib",
        "kmeans_clustering.joblib",
        "linear_regression.joblib",
        "cluster_labels.joblib",
        "residual_std.joblib",
    ]
    missing = [f for f in required_files if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        raise FileNotFoundError(
            "Models not found. Run python main.py --train-only first."
        )

    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    dt_model = joblib.load(os.path.join(MODELS_DIR, "decision_tree.joblib"))
    kmeans = joblib.load(os.path.join(MODELS_DIR, "kmeans_clustering.joblib"))
    lr_model = joblib.load(os.path.join(MODELS_DIR, "linear_regression.joblib"))
    cluster_labels = joblib.load(os.path.join(MODELS_DIR, "cluster_labels.joblib"))
    residual_std = joblib.load(os.path.join(MODELS_DIR, "residual_std.joblib"))

    return ModelBundle(
        scaler=scaler,
        encoder=encoder,
        dt_model=dt_model,
        kmeans=kmeans,
        lr_model=lr_model,
        cluster_labels=cluster_labels,
        residual_std=residual_std,
    )
