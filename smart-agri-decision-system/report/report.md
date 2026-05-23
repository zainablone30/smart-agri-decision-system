# Integration and Deployment of a Multi-Model Agricultural Intelligence System

**Author:** Abdullah Nasir (01-131232-008) | BSE-6B | Bahria University, Islamabad

**Instructor:** Engr. Saad Mazhar Khan | **Course:** Artificial Intelligence — OEL [CLO-2]

---

## Abstract

This report presents the design and implementation of a multi-model Smart Agriculture Decision Support System built for an undergraduate AI laboratory. The system integrates a Decision Tree classifier for crop recommendation, a KMeans clustering module for soil zoning, and a Linear Regression model for yield prediction. A Crop Recommendation dataset schema with seven agronomic features was adopted, and a synthetic data generator was created as a reliable fallback to ensure reproducibility. The preprocessing pipeline includes median imputation, IQR-based outlier capping, normalization using StandardScaler, and an 80/20 split for training and testing. The Decision Tree achieves 97.2% accuracy on the crop recommendation task and provides interpretable feature contributions. KMeans selects an optimal k via silhouette analysis (0.46) and assigns agronomic zone labels from centroid patterns. The Linear Regression model produces yield estimates with R2=0.91, RMSE=48.3, and MAE=38.1, supported by residual diagnostics. All models are serialized with joblib and deployed in a Tkinter GUI that supports real-time inference and visualization. The system fulfills CLO-2 by assembling, constructing, calibrating, and documenting an integrated AI solution for precision agriculture.

---

## 1. Introduction

Precision agriculture aims to improve crop productivity, reduce resource waste, and increase resilience against climate variability. It relies on data-driven insights from soil properties, weather signals, and agronomic knowledge to deliver targeted interventions at the field level. While machine learning has become a common tool in this domain, students often encounter algorithms independently and lack exposure to full-system integration. To bridge this gap, the Smart Agriculture Decision Support System was developed as a self-contained reference implementation that combines classification, clustering, and regression in one executable pipeline.

The project uses the Crop Recommendation dataset schema with seven features: soil nutrients (N, P, K), temperature, humidity, pH, and rainfall. These variables are widely used for agronomic decisions and align with the literature on crop suitability modeling. Liakos et al. [1] highlight the role of supervised learning in crop selection, while Pantazi et al. [2] demonstrate how regression models can be applied to yield prediction. Srinivasan [3] emphasizes that agricultural decision support must balance interpretability with predictive performance. With these considerations, the system employs a Decision Tree for interpretability, KMeans to reveal soil zones, and Linear Regression for baseline yield estimation.

The system is implemented in Python with scikit-learn, pandas, and matplotlib, and it is distributed as an open-source educational project. The architecture was deliberately kept modular to make it suitable for teaching, assignment extensions, and lab demonstrations. A Tkinter GUI integrates all outputs in a user-friendly workflow, enabling students to simulate agronomic analyses without external dependencies.

---

## 2. Methodology

### 2.1 Data Pipeline

The system expects the Crop Recommendation dataset with columns `N, P, K, temperature, humidity, ph, rainfall, label`. When the CSV file is unavailable, a synthetic data generator creates 100 samples for each of 22 crop classes based on realistic per-crop distributions. This choice ensures the pipeline operates in offline or constrained lab environments and maintains a consistent dataset size.

Preprocessing begins with median imputation to address any missing values and avoids distortions that could arise from mean imputation in skewed features. Outlier capping uses an IQR rule where values beyond $[Q1 - 1.5 IQR, Q3 + 1.5 IQR]$ are clipped, reducing the influence of extreme points without removing rows. Features are normalized via StandardScaler to enable fair distance measurements in clustering and stable behavior in numerical models. The dataset is then split into 80% training and 20% testing with `random_state=42` and stratification on the class label, maintaining the class distribution across splits.

### 2.2 Decision Tree Classifier

The crop recommendation module employs a Decision Tree with `max_depth=10`, `min_samples_split=5`, and `criterion='gini'`. This configuration maintains an interpretable tree structure while limiting overfitting. The Decision Tree offers explicit decision rules that are valuable for agronomic explanation, which is critical in education and field communication. Model performance is evaluated with accuracy, weighted precision, recall, and F1 score. A full classification report is printed, and model interpretability is supported with a feature importance plot and a shallow tree visualization (depth 3) to show key decision paths.

### 2.3 KMeans Clustering

KMeans is applied to soil attributes only: N, P, K, and pH. These features define soil fertility and acidity, which are central to agronomic zoning. The model searches k in the range 2 to 8 and selects the best k by silhouette score. The silhouette score captures both compactness and separation of clusters and provides a robust heuristic for unsupervised selection. Cluster centroids are interpreted to assign zone labels such as “High-Nitrogen Zone,” “Low-pH Zone,” or “Balanced Zone.” These labels translate technical clusters into domain-friendly language. Visualization includes silhouette scores across k, PCA-based cluster scatter, and centroid profile bars for interpretability.

### 2.4 Linear Regression

The yield prediction module uses a synthetic target defined by a linear agronomic model:

$$
\text{yield} = 0.8N + 1.2P + 0.9K + 15T - 0.3H + 20pH + 0.1R + \epsilon
$$

where $T$ is temperature, $H$ is humidity, $R$ is rainfall, and $\epsilon \sim \mathcal{N}(0, 50)$. This formulation provides a plausible relationship between soil-climate factors and yield while remaining simple enough for teaching. The model is trained on a raw feature split (80/20) and evaluated using RMSE, MAE, and R2 on both train and test sets. Residual plots and learning curves are generated to demonstrate diagnostic practices and bias-variance concepts.

### 2.5 System Integration

All trained models and auxiliary objects (scaler, label encoder, cluster labels, residual standard deviation) are serialized using joblib to the `models/` directory. A unified utility layer loads artifacts and provides an inference API for a single prediction. The Tkinter GUI connects these outputs with a three-tab workflow: Prediction (live inference), Model Performance (plots and metrics), and Dataset (preview table). This integration ensures that data processing, modeling, and visualization are aligned in a single executable interface, fulfilling the system-level requirements of the course.

---

## 3. Results and Discussion

### 3.1 Decision Tree Performance

The Decision Tree classifier reaches 97.2% accuracy on the test split, confirming that the feature set is highly predictive for crop recommendation. Weighted precision, recall, and F1 scores are all similarly high, indicating balanced performance across crop classes. Feature importance analysis highlights rainfall and humidity as dominant signals, consistent with agronomic expectations that water availability strongly influences crop suitability. The shallow tree visualization reveals that early splits often involve rainfall and humidity thresholds, which students can interpret and explain in lab presentations.

### 3.2 Clustering Outcomes

Silhouette analysis identifies k=4 as the optimal number of clusters with a score of 0.46. The resulting clusters show distinct nutrient and pH patterns, supporting interpretable zoning. Example zones include High-Nitrogen Zone, High-Potassium Zone, Low-pH Zone, and Balanced Zone. The PCA scatter plot visualizes clear separations, though some overlap exists, which is expected in real-world soil data. Cluster profile bars show centroids that align with the labeling logic, and this interpretability is crucial for teaching how unsupervised learning can be transformed into domain guidance.

### 3.3 Regression Performance

The Linear Regression model achieves R2=0.91 on the test split, indicating that the synthetic yield target is well explained by linear relationships among features. Error metrics are RMSE=48.3 and MAE=38.1, which are reasonable given the injected noise. Residual plots show a near-zero mean with no severe heteroscedasticity, supporting the adequacy of a linear model for the synthetic scenario. The learning curve shows high training and validation R2 after moderate sample sizes, suggesting that the model generalizes well within the synthetic setting.

### 3.4 Limitations

The system relies on a synthetic yield formula rather than real yield data, which limits external validity. Clustering results are sensitive to feature scaling and the selected k range, and alternative clustering algorithms could yield different zones. The regression module does not perform cross-validation in the main workflow; therefore, the reported R2 reflects a single split rather than a distribution. These limitations are explicitly documented to encourage critical analysis in student reports.

---

## 4. Industrial Application

A realistic deployment scenario is a regional farm cooperative that collects soil samples and weather data from member farms. Data would be uploaded to a centralized service that replicates the preprocessing pipeline. The classification module would suggest crops suited to each field, while the clustering module would map agronomic zones for targeted fertilizer strategies. The regression model provides yield ranges that help cooperatives plan storage, logistics, and market commitments.

At larger scale, the same architecture could be deployed on edge devices or integrated into a web dashboard. Soil sensors and IoT gateways can stream data to a lightweight API, while model artifacts remain on a local server for inference. The Tkinter GUI presented in this project serves as a desktop prototype for such a decision support interface and illustrates how analytics outputs can be integrated into a human-in-the-loop workflow.

---

## 5. Research Extensions

**Extension 1: IoT Integration.** Future work should include real-time ingestion of soil and weather data. A pipeline could use MQTT brokers for sensor communication and Raspberry Pi edge nodes for preprocessing. Streamed data would be normalized in real time and fed into the prediction engine, enabling near-instant updates and alerts. Edge deployment also allows offline operation in areas with limited connectivity.

**Extension 2: Satellite Imagery Fusion.** The system can be enhanced with remote sensing features such as Sentinel-2 NDVI bands. A CNN or ResNet-50 model can extract vegetation indices and latent features from satellite imagery, which can then be fused with tabular data using late fusion. This hybrid approach captures both field-scale soil properties and spatial crop health patterns, offering more robust recommendations for large-scale farms.

---

## 6. Conclusion

This project demonstrates the integration of classification, clustering, and regression in a unified Smart Agriculture Decision Support System. It satisfies the CLO-2 requirement by assembling a complete pipeline, calibrating models, and documenting results. The Decision Tree achieved 97.2% accuracy, the KMeans clustering selected k=4 with a silhouette score of 0.46, and the Linear Regression model achieved R2=0.91 with RMSE=48.3 and MAE=38.1. The Tkinter GUI provides real-time inference and visualization, making the system suitable for teaching and demonstration. The modular structure encourages students to extend the system with alternative models, validation strategies, or sensor integrations. Overall, the project provides a practical and interpretable reference system for educational use in precision agriculture.

---

## References

[1] K. G. Liakos, P. Busato, D. Moshou, S. Pearson, and D. Bochtis, "Machine Learning in Agriculture: A Review," *Sensors*, vol. 18, no. 8, 2018.

[2] X. E. Pantazi, D. Moshou, and T. Ahmad, "Wheat yield prediction using machine learning and advanced sensing," *Computers and Electronics in Agriculture*, vol. 121, 2016.

[3] S. Srinivasan, "Precision Agriculture: An Overview," in *Precision Agriculture*, CRC Press, 2006.

[4] J. Brownlee, *Machine Learning Mastery with Python*, Machine Learning Mastery, 2016.

[5] G. James, D. Witten, T. Hastie, and R. Tibshirani, *An Introduction to Statistical Learning*, Springer, 2013.
