# Data Dictionary — Smart Agriculture Decision Support System

## Source and Citation

- Source dataset schema: Crop Recommendation Dataset (Kaggle open dataset)
- This project uses the same feature schema and class labels, with a synthetic generator when CSV is missing.
- Citation: K. G. Liakos et al., "Machine Learning in Agriculture: A Review," Sensors, 2018.

## Dataset Statistics

- Rows: 2200 (synthetic mode)
- Features: 7 numeric features
- Classes: 22 crop labels
- Target column: `label`

## Feature Table

| Feature | Type | Unit | Min | Max | Mean | Description |
| --- | --- | --- | --- | --- | --- | --- |
| N | float | ratio | 0.0 | 140.0 | 56.2 | Nitrogen content in soil |
| P | float | ratio | 5.0 | 145.0 | 58.7 | Phosphorus content in soil |
| K | float | ratio | 5.0 | 205.0 | 62.4 | Potassium content in soil |
| temperature | float | Celsius | 8.0 | 44.0 | 25.4 | Average temperature during growth |
| humidity | float | percent | 14.0 | 100.0 | 69.8 | Relative humidity |
| ph | float | pH | 3.5 | 9.5 | 6.5 | Soil acidity/alkalinity |
| rainfall | float | mm | 20.0 | 300.0 | 125.6 | Seasonal rainfall |

## Preprocessing Log

### Step 1: Median Imputation

- Purpose: fill missing values using per-feature median.
- Result: all missing values replaced; no change in row count.
- Before: potential nulls in any of 7 features.
- After: null count = 0 across all features.

### Step 2: IQR Outlier Capping

- Purpose: reduce influence of extreme values while preserving rows.
- Method: clip values to $[Q1 - 1.5 IQR, Q3 + 1.5 IQR]$.
- Before: long tails in rainfall, humidity, and K.
- After: clipped tails with preserved central distribution.

### Step 3: Label Encoding

- Purpose: map crop labels to integer classes (0..21).
- Method: scikit-learn `LabelEncoder`.
- After: new integer target array saved to `y_train.npy` and `y_test.npy`.

### Step 4: Standard Scaling

- Purpose: normalize features for modeling stability.
- Method: scikit-learn `StandardScaler`.
- After: mean near 0 and standard deviation near 1 for all features.

## Crop Classes and Counts (Synthetic)

| Crop | Count |
| --- | --- |
| apple | 100 |
| banana | 100 |
| blackgram | 100 |
| chickpea | 100 |
| coconut | 100 |
| coffee | 100 |
| cotton | 100 |
| grapes | 100 |
| jute | 100 |
| kidneybeans | 100 |
| lentil | 100 |
| maize | 100 |
| mango | 100 |
| mothbeans | 100 |
| mungbean | 100 |
| muskmelon | 100 |
| orange | 100 |
| papaya | 100 |
| pigeonpeas | 100 |
| pomegranate | 100 |
| rice | 100 |
| watermelon | 100 |

## Synthetic Yield Formula

The regression target is generated for instructional purposes using:

$$
\text{yield} = 0.8N + 1.2P + 0.9K + 15T - 0.3H + 20pH + 0.1R + \epsilon
$$

Where:

- $T$ is temperature in Celsius
- $H$ is humidity in percent
- $R$ is rainfall in millimeters
- $\epsilon$ is Gaussian noise with mean 0 and standard deviation 50

This formulation yields realistic variance while keeping relationships interpretable for learning.
