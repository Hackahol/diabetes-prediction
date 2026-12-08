# Diabetes Prediction Using Machine Learning

## Project Overview

This project focuses on predicting diabetes using patient health information and machine learning techniques.

The workflow includes data preprocessing, outlier detection, feature scaling, dimensionality reduction, class balancing, model training, model evaluation, and model persistence.

---

## Dataset

The dataset contains medical information for patients, including:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

### Target Variable

Outcome:

- 0 = Non-Diabetic
- 1 = Diabetic

---

## Data Preprocessing

Several preprocessing steps were performed before model training:

### Data Exploration

- Dataset inspection using `head()`
- Summary statistics using `describe()`
- Data type inspection using `info()`

### Data Quality Checks

- Missing value analysis
- Outlier detection using box plots
- Outlier removal using the Interquartile Range (IQR) method

### Correlation Analysis

A correlation heatmap was generated to understand relationships between features and the target variable.

### Feature Scaling

The dataset was standardized using:

```python
StandardScaler()
```

to ensure features were on the same scale.

### Dimensionality Reduction

Principal Component Analysis (PCA) was applied to reduce dimensionality and improve computational efficiency.

---

## Handling Class Imbalance

The dataset contained more diabetic than non-diabetic samples.

To address this imbalance, Synthetic Minority Oversampling Technique (SMOTE) was applied to the training data.

This helped create a more balanced dataset while avoiding data leakage.

---

## Machine Learning Models

The following models were trained and evaluated:

### Logistic Regression

Used as a baseline classification model.

### Random Forest Classifier

Used to capture non-linear relationships and improve predictive performance.

---

## Model Evaluation

Models were evaluated using:

- Classification Report
- Confusion Matrix
- Accuracy Score

Performance comparisons were conducted between Logistic Regression and Random Forest models.

---

## Model Persistence

Trained models were saved using Joblib.

```python
joblib.dump(
    lr_trained,
    "models/logistic_regression_model.pkl"
)

joblib.dump(
    rf_trained,
    "models/random_forest_model.pkl"
)
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Imbalanced-Learn (SMOTE)
- Joblib
- Jupyter Notebook

---

## Project Structure

```text
diabetes-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── diabettesdata_preprocessing.ipynb
│
├── models/
│   ├── logistic_regression_model.pkl
│   └── random_forest_model.pkl
│
├── images/
│   ├── correlation_heatmap.png
│   ├── boxplots.png
│   └── confusion_matrix.png
│
├── requirements.txt
│
└── README.md
```

---

## Future Improvements

- Hyperparameter tuning
- Feature importance analysis
- ROC-AUC evaluation
- Cross-validation
- Streamlit deployment
- Model monitoring and retraining

---

## Author

Machine Learning and Data Analytics Portfolio Project demonstrating:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- PCA
- SMOTE
- Model Development
- Model Evaluation
- Model Persistence

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/diabetes-prediction.git
```

Navigate to the project folder:

```bash
cd diabetes-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```