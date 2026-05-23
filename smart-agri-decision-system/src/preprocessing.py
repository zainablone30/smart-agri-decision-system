import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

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

FEATURE_RANGES = {
    "N": (0, 140),
    "P": (5, 145),
    "K": (5, 205),
    "temperature": (8, 44),
    "humidity": (14, 100),
    "ph": (3.5, 9.5),
    "rainfall": (20, 300),
}

CROP_STATS = {
    "apple": {"N": (20, 8), "P": (130, 10), "K": (200, 8), "temperature": (22, 2), "humidity": (80, 6), "ph": (5.8, 0.3), "rainfall": (120, 20)},
    "banana": {"N": (100, 12), "P": (75, 12), "K": (60, 10), "temperature": (27, 2), "humidity": (80, 5), "ph": (6.5, 0.4), "rainfall": (200, 30)},
    "blackgram": {"N": (40, 8), "P": (70, 10), "K": (25, 8), "temperature": (25, 2), "humidity": (65, 6), "ph": (6.7, 0.4), "rainfall": (75, 12)},
    "chickpea": {"N": (20, 6), "P": (60, 12), "K": (20, 6), "temperature": (24, 2), "humidity": (55, 5), "ph": (7.0, 0.3), "rainfall": (65, 10)},
    "coconut": {"N": (25, 6), "P": (20, 5), "K": (30, 6), "temperature": (27, 2), "humidity": (85, 5), "ph": (6.4, 0.3), "rainfall": (230, 25)},
    "coffee": {"N": (90, 12), "P": (25, 6), "K": (35, 7), "temperature": (23, 2), "humidity": (70, 6), "ph": (6.0, 0.3), "rainfall": (160, 18)},
    "cotton": {"N": (120, 12), "P": (45, 8), "K": (45, 8), "temperature": (28, 2), "humidity": (50, 6), "ph": (6.6, 0.3), "rainfall": (70, 12)},
    "grapes": {"N": (25, 6), "P": (130, 10), "K": (200, 10), "temperature": (24, 2), "humidity": (75, 6), "ph": (6.8, 0.3), "rainfall": (90, 15)},
    "jute": {"N": (80, 10), "P": (45, 7), "K": (55, 8), "temperature": (26, 2), "humidity": (80, 6), "ph": (6.5, 0.3), "rainfall": (200, 25)},
    "kidneybeans": {"N": (30, 6), "P": (65, 8), "K": (30, 6), "temperature": (21, 2), "humidity": (55, 6), "ph": (6.2, 0.3), "rainfall": (100, 15)},
    "lentil": {"N": (18, 5), "P": (68, 8), "K": (22, 5), "temperature": (18, 2), "humidity": (60, 6), "ph": (6.8, 0.3), "rainfall": (90, 12)},
    "maize": {"N": (60, 10), "P": (50, 8), "K": (40, 8), "temperature": (26, 2), "humidity": (60, 6), "ph": (6.6, 0.3), "rainfall": (110, 15)},
    "mango": {"N": (25, 6), "P": (30, 7), "K": (40, 8), "temperature": (28, 2), "humidity": (70, 6), "ph": (6.4, 0.3), "rainfall": (130, 20)},
    "mothbeans": {"N": (25, 5), "P": (45, 8), "K": (20, 5), "temperature": (30, 2), "humidity": (55, 6), "ph": (7.1, 0.3), "rainfall": (40, 10)},
    "mungbean": {"N": (30, 6), "P": (50, 8), "K": (25, 6), "temperature": (27, 2), "humidity": (70, 6), "ph": (6.8, 0.3), "rainfall": (95, 12)},
    "muskmelon": {"N": (110, 12), "P": (60, 8), "K": (20, 6), "temperature": (28, 2), "humidity": (75, 6), "ph": (6.4, 0.3), "rainfall": (65, 12)},
    "orange": {"N": (15, 5), "P": (10, 4), "K": (15, 4), "temperature": (22, 2), "humidity": (85, 5), "ph": (6.3, 0.3), "rainfall": (110, 20)},
    "papaya": {"N": (50, 8), "P": (55, 8), "K": (50, 8), "temperature": (30, 2), "humidity": (70, 6), "ph": (6.6, 0.3), "rainfall": (140, 18)},
    "pigeonpeas": {"N": (30, 6), "P": (60, 8), "K": (25, 6), "temperature": (27, 2), "humidity": (65, 6), "ph": (6.5, 0.3), "rainfall": (90, 12)},
    "pomegranate": {"N": (20, 5), "P": (15, 4), "K": (40, 6), "temperature": (24, 2), "humidity": (65, 6), "ph": (6.9, 0.3), "rainfall": (50, 10)},
    "rice": {"N": (80, 10), "P": (40, 7), "K": (40, 7), "temperature": (26, 2), "humidity": (85, 5), "ph": (6.5, 0.3), "rainfall": (230, 30)},
    "watermelon": {"N": (95, 12), "P": (60, 8), "K": (25, 6), "temperature": (28, 2), "humidity": (80, 5), "ph": (6.2, 0.3), "rainfall": (55, 10)},
}


def _generate_synthetic_data(rows_per_crop=100, seed=42):
    rng = np.random.default_rng(seed)
    frames = []
    for crop in CROP_NAMES:
        stats = CROP_STATS[crop]
        data = {}
        for feature in FEATURE_COLS:
            mean, std = stats[feature]
            values = rng.normal(mean, std, rows_per_crop)
            low, high = FEATURE_RANGES[feature]
            data[feature] = np.clip(values, low, high)
        data["label"] = [crop] * rows_per_crop
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def _cap_outliers_iqr(df, columns):
    capped = df.copy()
    for col in columns:
        q1 = capped[col].quantile(0.25)
        q3 = capped[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        capped[col] = capped[col].clip(lower, upper)
    return capped


def _save_eda_plots(df):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sns.set_style("whitegrid")

    plt.figure(figsize=(12, 8))
    df[FEATURE_COLS].hist(bins=20, figsize=(12, 8), color="#6aa84f")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "data_distribution.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(9, 7))
    corr = df[FEATURE_COLS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "correlation_heatmap.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    df["label"].value_counts().sort_values(ascending=False).plot(kind="bar", color="#93c47d")
    plt.title("Class Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=200)
    plt.close()


def load_and_preprocess():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(DATA_DIR, "crop_recommendation.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = _generate_synthetic_data()
        df.to_csv(csv_path, index=False)

    df = df.copy()
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    df = _cap_outliers_iqr(df, FEATURE_COLS)

    df_raw = df.copy()
    X_raw = df_raw[FEATURE_COLS].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"].values)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLS].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(MODELS_DIR, "label_encoder.joblib"))

    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(DATA_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test)

    _save_eda_plots(df_raw)

    return X_train, X_test, y_train, y_test, FEATURE_COLS, X_raw, df_raw
