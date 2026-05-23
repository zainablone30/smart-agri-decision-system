import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib

from utils import format_metrics_table

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def train_decision_tree(X_train, X_test, y_train, y_test, feature_names, class_names):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        criterion="gini",
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print("Decision Tree Metrics")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    metrics_dict = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-7:]
    plt.figure(figsize=(8, 5))
    bars = plt.barh(
        [feature_names[i] for i in top_idx],
        importances[top_idx],
        color="#6aa84f",
    )
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f"{width:.2f}")
    plt.title("Top 7 Feature Importances")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=200)
    plt.close()

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
    )
    plt.title("Decision Tree Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(12, 6))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        max_depth=3,
        rounded=True,
    )
    plt.title("Decision Tree Visualization (Depth <= 3)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "decision_tree_viz.png"), dpi=200)
    plt.close()

    joblib.dump(model, os.path.join(MODELS_DIR, "decision_tree.joblib"))
    return model, metrics_dict


def _assign_zone_labels(centroids):
    labels = []
    mean_vals = centroids.mean(axis=0)
    for idx, centroid in enumerate(centroids):
        n_val, p_val, k_val, ph_val = centroid
        label = "Balanced Zone"
        if ph_val < 5.8:
            label = "Low-pH Zone"
        elif ph_val > 7.8:
            label = "High-pH Zone"
        elif n_val >= mean_vals[0] and n_val >= p_val and n_val >= k_val:
            label = "High-Nitrogen Zone"
        elif p_val >= mean_vals[1] and p_val >= n_val and p_val >= k_val:
            label = "High-Phosphorus Zone"
        elif k_val >= mean_vals[2] and k_val >= n_val and k_val >= p_val:
            label = "High-Potassium Zone"

        if label in labels:
            label = f"{label} {idx + 1}"
        labels.append(label)
    return labels


def train_clustering(X_raw_soil, feature_names):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    soil_features = ["N", "P", "K", "ph"]
    soil_idx = [feature_names.index(col) for col in soil_features]
    soil_data = X_raw_soil[:, soil_idx]

    best_k = 2
    best_score = -1
    scores = []
    for k in range(2, 9):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(soil_data)
        score = silhouette_score(soil_data, labels)
        scores.append((k, score))
        if score > best_score:
            best_score = score
            best_k = k

    optimal_k = best_k
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(soil_data)
    centroids = kmeans.cluster_centers_
    cluster_label_list = _assign_zone_labels(centroids)

    plt.figure(figsize=(6, 4))
    plt.plot([s[0] for s in scores], [s[1] for s in scores], marker="o", color="#6aa84f")
    plt.title("Silhouette Scores by k")
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "silhouette_scores.png"), dpi=200)
    plt.close()

    scaler = StandardScaler()
    soil_scaled = scaler.fit_transform(soil_data)
    pca = PCA(n_components=2, random_state=42)
    soil_pca = pca.fit_transform(soil_scaled)
    centroids_pca = pca.transform(scaler.transform(centroids))

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(
        soil_pca[:, 0],
        soil_pca[:, 1],
        c=cluster_ids,
        cmap="viridis",
        alpha=0.7,
    )
    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c="red", marker="x", s=120)
    plt.title("Soil Cluster Scatter (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cluster_scatter.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    x = np.arange(len(soil_features))
    width = 0.8 / optimal_k
    for idx, centroid in enumerate(centroids):
        plt.bar(x + idx * width, centroid, width=width, label=cluster_label_list[idx])
    plt.xticks(x + width * (optimal_k - 1) / 2, soil_features)
    plt.title("Cluster Profiles (Centroids)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cluster_profiles.png"), dpi=200)
    plt.close()

    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_clustering.joblib"))
    joblib.dump(cluster_label_list, os.path.join(MODELS_DIR, "cluster_labels.joblib"))

    return kmeans, optimal_k, best_score, cluster_label_list


def _generate_yield_targets(X, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 50, size=X.shape[0])
    N = X[:, 0]
    P = X[:, 1]
    K = X[:, 2]
    temperature = X[:, 3]
    humidity = X[:, 4]
    ph = X[:, 5]
    rainfall = X[:, 6]
    return (
        0.8 * N
        + 1.2 * P
        + 0.9 * K
        + 15 * temperature
        - 0.3 * humidity
        + 20 * ph
        + 0.1 * rainfall
        + noise
    )


def train_linear_regression(X_train, X_test, y_train, y_test):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    y_train_yield = _generate_yield_targets(X_train, seed=42)
    y_test_yield = _generate_yield_targets(X_test, seed=123)

    model = LinearRegression()
    model.fit(X_train, y_train_yield)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    rmse_train = mean_squared_error(y_train_yield, train_pred, squared=False)
    mae_train = mean_absolute_error(y_train_yield, train_pred)
    r2_train = r2_score(y_train_yield, train_pred)

    rmse_test = mean_squared_error(y_test_yield, test_pred, squared=False)
    mae_test = mean_absolute_error(y_test_yield, test_pred)
    r2_test = r2_score(y_test_yield, test_pred)

    summary = pd.DataFrame(
        [
            ["Train", rmse_train, mae_train, r2_train],
            ["Test", rmse_test, mae_test, r2_test],
        ],
        columns=["Split", "RMSE", "MAE", "R2"],
    )
    print("Linear Regression Metrics")
    print(summary.to_string(index=False))

    residuals = y_test_yield - test_pred
    residual_std = float(np.std(residuals))

    plt.figure(figsize=(6, 4))
    plt.scatter(test_pred, residuals, alpha=0.6, color="#6aa84f")
    plt.axhline(0, color="gray", linestyle="--")
    plt.title("Residual Plot")
    plt.xlabel("Predicted")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "residual_plot.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter(y_test_yield, test_pred, alpha=0.6, color="#93c47d")
    min_val = min(y_test_yield.min(), test_pred.min())
    max_val = max(y_test_yield.max(), test_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color="gray", linestyle="--")
    plt.title("Actual vs Predicted Yield")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "actual_vs_predicted.png"), dpi=200)
    plt.close()

    train_sizes, train_scores, test_scores = learning_curve(
        model, X_train, y_train_yield, cv=5, scoring="r2", n_jobs=None
    )
    plt.figure(figsize=(6, 4))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), label="Train", color="#6aa84f")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), label="Validation", color="#38761d")
    plt.title("Learning Curve")
    plt.xlabel("Training Examples")
    plt.ylabel("R2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "learning_curve.png"), dpi=200)
    plt.close()

    joblib.dump(model, os.path.join(MODELS_DIR, "linear_regression.joblib"))
    joblib.dump(residual_std, os.path.join(MODELS_DIR, "residual_std.joblib"))

    return model, rmse_test, mae_test, r2_test, residual_std


def train_all_models(X_train, X_test, y_train, y_test, feature_names, X_raw, df_raw):
    class_names = sorted(df_raw["label"].unique().tolist())

    dt_model, dt_metrics = train_decision_tree(
        X_train, X_test, y_train, y_test, feature_names, class_names
    )

    kmeans, optimal_k, silhouette_val, cluster_labels = train_clustering(X_raw, feature_names)

    X_raw_all = df_raw[feature_names].values
    X_train_raw, X_test_raw = train_test_split(
        X_raw_all, test_size=0.2, random_state=42
    )

    lr_model, rmse, mae, r2, residual_std = train_linear_regression(
        X_train_raw, X_test_raw, y_train, y_test
    )

    summary = {
        "Decision Tree Accuracy": f"{dt_metrics['accuracy']:.4f}",
        "KMeans Optimal k": str(optimal_k),
        "KMeans Silhouette": f"{silhouette_val:.4f}",
        "Linear Regression R2": f"{r2:.4f}",
        "Linear Regression RMSE": f"{rmse:.2f}",
        "Linear Regression MAE": f"{mae:.2f}",
    }

    summary_text = format_metrics_table(summary)
    print("\nSummary Metrics")
    print(summary_text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "metrics_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)

    return {
        "decision_tree": dt_model,
        "kmeans": kmeans,
        "linear_regression": lr_model,
        "cluster_labels": cluster_labels,
        "residual_std": residual_std,
    }
