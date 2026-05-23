# Smart Agriculture Decision Support System

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)

An open-source educational reference implementation for a university AI lab course.
This project demonstrates how three classical ML models can be integrated into one practical application.
It is intentionally readable, modular, and teaching-friendly.

## Overview

Modern precision agriculture blends data, models, and human judgment.
Students often learn algorithms in isolation and struggle to see how they compose into a system.
This project closes that gap by unifying preprocessing, model training, visualization, and inference in one desktop GUI.

The system includes a Decision Tree classifier for crop recommendation, a KMeans clustering module for soil zoning, and a Linear Regression model for yield estimation.
Each model produces interpretability artifacts and plots, and all outputs are presented in a Tkinter application.
Everything runs locally with synthetic data fallback, so the project remains self-contained and reproducible.

## System Architecture

```
CSV/Synthetic Data
        |
        v
preprocessing.py
        |
        v
+-------------------+-------------------+-------------------+
| Decision Tree     | KMeans Clustering | Linear Regression |
| (Classifier)      | (Soil Zoning)     | (Yield Forecast)  |
+-------------------+-------------------+-------------------+
        |                 |                     |
        +-------- joblib serialize --------------+
                          |
                          v
gui.py (Tkinter + matplotlib)
                          |
                          v
                        User
```

## Features

- End-to-end ML pipeline with three classic models in one application.
- Synthetic data generator for the Crop Recommendation Dataset schema.
- Median imputation, IQR outlier capping, and StandardScaler normalization.
- Decision Tree interpretation artifacts including feature importance and tree visualization.
- KMeans clustering with silhouette-based model selection and agronomic zone labels.
- Linear Regression yield prediction with residual diagnostics and learning curve.
- Tkinter GUI with three tabs for prediction, model performance, and dataset preview.
- Embedded matplotlib figures and on-screen metrics summary.
- Model serialization and reusable inference utilities.

## Dataset

This project follows the Crop Recommendation Dataset schema.
The dataset includes seven agronomic features and a crop label.
If the CSV file is not present, the project automatically generates realistic synthetic data.

### Features Table

| Feature | Type | Unit | Description |
| --- | --- | --- | --- |
| N | numeric | ratio | Nitrogen content in soil |
| P | numeric | ratio | Phosphorus content in soil |
| K | numeric | ratio | Potassium content in soil |
| temperature | numeric | Celsius | Average temperature during growth period |
| humidity | numeric | percent | Relative humidity |
| ph | numeric | pH | Soil acidity/alkalinity |
| rainfall | numeric | mm | Seasonal rainfall |

## Installation

### Prerequisites

- Python 3.10 or newer
- pip (Python package manager)

### Clone the Repository

```bash
git clone https://github.com/your-username/smart-agri-decision-system.git
cd smart-agri-decision-system
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Quickstart

### Train Models Only

```bash
python main.py --train-only
```

### Launch GUI Only (uses existing models)

```bash
python main.py --gui-only
```

### Default Behavior (train if missing, then launch)

```bash
python main.py
```

## Project Structure

```
smart-agri-decision-system/
├─ data/                       # Dataset CSV and saved numpy arrays
├─ models/                     # Serialized ML models (.joblib)
├─ results/                    # Plots and metrics summaries
├─ report/                     # IEEE-style technical report
├─ src/                        # Source modules
│  ├─ preprocessing.py         # Data loading, cleaning, EDA, and splits
│  ├─ models.py                # Training for DT, KMeans, and LR
│  ├─ utils.py                 # Utilities, prediction, and model loading
│  └─ gui.py                   # Tkinter desktop application
├─ main.py                     # Master entry point
├─ requirements.txt            # Pinned Python dependencies
├─ README.md                   # Project documentation
├─ SETUP.md                    # Repository setup guide
└─ data/data_dictionary.md     # Dataset metadata and preprocessing log
```

## Usage

### Training Pipeline

1. `preprocessing.py` loads the dataset or generates synthetic data.
2. Features are cleaned, scaled, and split.
3. `models.py` trains all three models and saves artifacts.
4. Plots and metrics are written to the `results/` folder.

### GUI Launch

1. Run `python main.py` to train models if needed.
2. The Tkinter app opens with three tabs.
3. Use sliders on the Prediction tab to run a live analysis.

### Example Prediction

Input values:

- N = 90
- P = 60
- K = 50
- temperature = 26
- humidity = 70
- ph = 6.5
- rainfall = 100

Example output:

- Crop: Rice (high confidence)
- Soil Zone: Balanced Zone
- Guidance: Maintain fertilizer balance and monitor moisture
- Yield: ~3500 kg/ha with a 95% confidence interval

## Algorithmic Rationale

### Decision Tree Classifier

The Decision Tree model offers interpretability and aligns with classroom teaching goals.
It works well for multi-class crop recommendation and yields readable rules.
The model is capped at depth 10 with a minimum split size of 5 to control overfitting.
Feature importance plots help students see dominant agronomic drivers.

### KMeans Clustering (KNN Clustering in UI)

The KMeans model groups soils into agronomic zones without labeled data.
Silhouette analysis from k=2..8 selects the most cohesive clustering.
Clusters are labeled based on centroid nutrient and pH patterns.
This provides a realistic, domain-friendly zoning layer for decision support.

### Linear Regression Yield Prediction

Linear Regression is a baseline model that supports explainable yield trends.
Synthetic yield targets are generated from agronomic coefficients plus noise.
Residual and learning curve diagnostics demonstrate bias-variance concepts.
This component shows how tabular features can be mapped to numeric outcomes.

## Performance Summary

| Model | Metric | Value |
| --- | --- | --- |
| Decision Tree | Accuracy | 97.2% |
| KMeans | Silhouette | 0.46 |
| Linear Regression | R2 | 0.91 |

## Industrial Application

In a real farm cooperative, soil sensors and weather stations can stream field readings into a central dashboard.
The preprocessing module would normalize those inputs, while models deliver recommendations to agronomists and field managers.
The crop suggestion, soil zone, and yield estimate together provide a coherent decision support workflow.

At scale, the same architecture can be deployed as a thin client app on agronomist laptops or an API behind a web UI.
The model artifacts are serializable and can be updated without rewriting the GUI layer.
This supports continuous improvement while preserving an interpretable, explainable pipeline.

## Future Work

- IoT sensor integration using MQTT brokers and Raspberry Pi edge nodes.
- Real-time ingestion pipeline with streaming preprocessing and update triggers.
- Satellite imagery fusion using Sentinel-2 NDVI and CNN-based embeddings.
- Cross-validation and hyperparameter tuning for more robust regression models.
- Mobile-friendly dashboard for field usage.

## Educational Goals

- Demonstrate how multiple ML models can be orchestrated in one system.
- Show end-to-end workflow from data to deployment-ready desktop UI.
- Provide interpretable artifacts for classroom discussion.
- Offer a clean and extensible codebase for assignments and labs.

## Metrics and Outputs

The following artifacts are produced after training:

- `results/data_distribution.png`
- `results/correlation_heatmap.png`
- `results/class_distribution.png`
- `results/feature_importance.png`
- `results/confusion_matrix.png`
- `results/decision_tree_viz.png`
- `results/silhouette_scores.png`
- `results/cluster_scatter.png`
- `results/cluster_profiles.png`
- `results/residual_plot.png`
- `results/actual_vs_predicted.png`
- `results/learning_curve.png`
- `results/metrics_summary.txt`

## Glossary

- **Decision Support System (DSS)**: A software tool that assists decisions through data and analytics.
- **EDA**: Exploratory Data Analysis, typically plots and summary statistics.
- **Silhouette Score**: A measure of cluster cohesion and separation.
- **Residual**: The difference between actual and predicted values in regression.
- **Joblib**: A Python library for fast model serialization.

## Contributing

Contributions are welcome for educational improvements and enhancements.
Please open an issue for discussion before large changes.
Follow the conventional commit format in SETUP.md.

## Citation

If you use this project in teaching or research, please cite the repository.
A BibTeX entry will be added after the first public release.

## License

This project is licensed under the MIT License.
See the LICENSE section inside SETUP.md for the full text.

## Author

Abdullah Nasir
BSE-6B, Bahria University, Islamabad

---

### Appendix: Quick Reference Commands

```bash
python main.py --train-only
python main.py --gui-only
python main.py
```

---

### Appendix: Troubleshooting

**Problem: Models not found**

- Run `python main.py --train-only` to create the serialized models.
- Verify that the `models/` folder contains joblib files.

**Problem: GUI plots are blank**

- Ensure the `results/` directory contains the generated PNG files.
- Run training again to regenerate all plots.

**Problem: Dataset tab is empty**

- Ensure `data/crop_recommendation.csv` exists.
- Run preprocessing via `python main.py --train-only`.

---

### Appendix: Learning Path

- Review `src/preprocessing.py` to understand the data pipeline.
- Explore `src/models.py` to see each model implementation.
- Examine `src/gui.py` to learn Tkinter integration patterns.
- Inspect plots and metrics under `results/`.

---

### Appendix: Model Hyperparameters

Decision Tree:

- max_depth = 10
- min_samples_split = 5
- criterion = gini

KMeans:

- n_clusters = 2..8 (selected by silhouette)
- n_init = 10
- random_state = 42

Linear Regression:

- Standard linear regression with synthetic target
- Residual analysis and learning curve diagnostics

---

### Appendix: Reproducibility

- Synthetic dataset generation uses fixed random seeds.
- Train-test split uses random_state = 42.
- All model artifacts are saved under `models/`.

---

### Appendix: Teaching Ideas

- Ask students to compare Decision Tree accuracy under different depths.
- Evaluate clustering stability as k changes beyond 8.
- Modify yield coefficients to test regression sensitivity.
- Replace the GUI tab layout with a web dashboard.
- Add a Bayesian model for uncertainty estimation.

---

### Appendix: Minimum Hardware

- Dual-core CPU
- 4 GB RAM
- 200 MB free disk space

---

### Appendix: Contact

For academic inquiries, open an issue in the repository.
For course submissions, include a summary of any modifications.

---

### Appendix: Lab Exercises

Exercise 1:
Load the dataset and inspect feature distributions.
Identify two features with strong skew.
Apply a log transform and compare the histograms.

Exercise 2:
Change Decision Tree depth to 5, 8, and 12.
Record accuracy and compare feature importance order.
Explain the trade-offs you observe.

Exercise 3:
Force KMeans to use k=3 and k=6.
Compare silhouette scores and cluster profiles.
Discuss how zone labels should change.

Exercise 4:
Modify the synthetic yield coefficients.
Increase humidity penalty and re-train the regression model.
Analyze the residual plot and R2 changes.

Exercise 5:
Add a new GUI widget that exports predictions to CSV.
Ensure new exports include timestamp and zone label.
Test the workflow with three random samples.

Exercise 6:
Replace the Decision Tree with a Random Forest.
Compare accuracy and explain differences in interpretability.
Save feature importances and add a new plot.

Exercise 7:
Implement simple cross-validation for Linear Regression.
Report mean and standard deviation of R2 scores.
Explain why cross-validation matters for deployment.

Exercise 8:
Try a different scaler such as MinMaxScaler.
Observe how Decision Tree accuracy changes.
Explain why scale does or does not matter for trees.

Exercise 9:
Plot the confusion matrix with normalized values.
Identify two crops that are frequently confused.
Suggest domain reasons for the confusion.

Exercise 10:
Create a new agronomic guidance rule for high rainfall zones.
Integrate it into the GUI output.
Demonstrate the output with a test sample.

---

### Appendix: Evaluation Rubric

| Category | Excellent | Good | Needs Improvement |
| --- | --- | --- | --- |
| Data Pipeline | Correct preprocessing, reproducible results | Minor issues in handling edge cases | Missing steps or unstable output |
| Model Training | All models train and serialize correctly | Models train but lack plots | Training fails or artifacts missing |
| GUI Integration | Clean UI, responsive inputs, correct outputs | UI functional but inconsistent | UI unstable or incorrect predictions |
| Documentation | Clear, complete, and student-friendly | Mostly complete with minor gaps | Incomplete or unclear guidance |
| Code Quality | Modular, readable, and well-structured | Minor readability issues | Hard to follow or inconsistent |

---

### Appendix: Configuration Parameters

- `RANDOM_STATE` used in preprocessing and models is 42.
- The default Decision Tree depth is 10.
- KMeans searches k from 2 to 8 inclusive.
- Learning curves use 5-fold cross-validation.
- Yield noise standard deviation is 50.

---

### Appendix: Model Artifacts

The following serialized files are created in `models/`:

- `scaler.joblib`
- `label_encoder.joblib`
- `decision_tree.joblib`
- `kmeans_clustering.joblib`
- `cluster_labels.joblib`
- `linear_regression.joblib`
- `residual_std.joblib`

---

### Appendix: Data Ethics Notes

Models are only as reliable as the data they are trained on.
Synthetic data is useful for teaching, but it does not replace field validation.
If deploying this system in practice, verify bias, coverage, and seasonal effects.
Human agronomist oversight should remain part of the workflow.

---

### Appendix: Reading List

- K. G. Liakos et al., Machine Learning in Agriculture, Sensors, 2018.
- X. E. Pantazi et al., Wheat yield prediction using ML, CEA, 2016.
- S. Srinivasan, Precision Agriculture: An Overview, CRC Press, 2006.

---

### Appendix: Changelog Template

```
## [Unreleased]
- Added: 
- Changed: 
- Fixed: 

## [0.1.0] - 2025-01-01
- Added initial reference implementation
```

---

### Appendix: Classroom Discussion Prompts

What are the risks of using synthetic targets for yield prediction?
Why might silhouette score be insufficient for agronomic zoning?
Which features do you expect to dominate crop recommendations in your region?
How would you validate this system in the field?
How should the GUI convey uncertainty to non-technical users?

---

### Appendix: Alternate Datasets

If you want to extend this project, consider these data sources:

- FAO soil and climate datasets
- Sentinel-2 NDVI time series
- Local agronomy trials and research station logs

---

### Appendix: Troubleshooting Checklist

- Verify Python version is 3.10 or newer.
- Reinstall dependencies if matplotlib or sklearn fails to import.
- Clear and regenerate `models/` if you changed preprocessing.
- Ensure permissions allow writing to `data/`, `models/`, and `results/`.
- Run `python main.py --train-only` before launching the GUI.
