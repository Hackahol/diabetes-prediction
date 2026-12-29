# Diabetes Prediction Using Machine Learning

## Project Overview

This project explores the use of machine learning algorithms to predict diabetes outcomes using health-related features.

The primary objective is to develop and evaluate classification models capable of distinguishing between diabetes-positive and diabetes-negative observations.

The project focuses on data preprocessing, exploratory data analysis, handling class imbalance, model training, and performance evaluation.

Two machine learning algorithms were investigated:

- **Logistic Regression**
- **Random Forest Classifier**

Several preprocessing and modeling techniques were also explored, including:

- Outlier detection and treatment
- Feature scaling
- Principal Component Analysis (PCA)
- Synthetic Minority Over-sampling Technique (SMOTE)
- Class weighting

The models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

> **Disclaimer:** This project is intended for educational and research purposes only. It is not a clinically validated diabetes diagnosis or screening tool.

---

## Project Objectives

1. Explore and understand the diabetes dataset.
2. Identify missing values, unusual observations, and potential outliers.
3. Prepare the dataset for machine learning.
4. Train Logistic Regression and Random Forest models.
5. Investigate the impact of class imbalance on model performance.
6. Compare different preprocessing and modeling techniques.
7. Evaluate performance using multiple classification metrics.
8. Identify a promising model for further validation.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Scikit-learn | Machine learning and evaluation |
| Imbalanced-learn | SMOTE oversampling |
| Jupyter Notebook | Experimentation and analysis |
| Git & GitHub | Version control and project sharing |

---

## Exploratory Data Analysis

Exploratory data analysis was performed to investigate the dataset's structure, distributions, and potential data quality issues.

### Outlier Analysis

Boxplots were used to identify extreme values in features such as:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

The distributions were examined before and after outlier treatment.

The updated boxplots showed that several extreme observations had been removed, although some potential outliers remained.

Outlier removal was treated cautiously because extreme health measurements may contain useful predictive information.

### Data Quality Considerations

Zero values in certain medical measurements may indicate missing or invalid observations.

Such values require investigation and appropriate treatment rather than automatic removal.

## Machine Learning Models

### 1. Logistic Regression

Logistic Regression was used as a baseline classification algorithm.

Its performance was evaluated before and after experimenting with SMOTE and PCA.

### 2. Random Forest Classifier

Random Forest was used to investigate whether an ensemble learning approach could improve classification performance.

Several configurations were evaluated:

1. Baseline Random Forest
2. Random Forest with SMOTE and PCA
3. Random Forest with SMOTE without PCA
4. Random Forest with SMOTE and class weighting
5. Random Forest without SMOTE

---

## Model Performance Comparison

The following results were obtained from a test set containing 128 observations:

- 92 Class 0 observations
- 36 Class 1 observations

### Random Forest Results

| Configuration | Accuracy | Class 1 Recall | Class 1 F1 |
|---|---:|---:|---:|
| Initial baseline | 75.00% | 50% | 0.53 |
| SMOTE + PCA | 70.31% | 61% | 0.54 |
| SMOTE without PCA | 74.22% | 61% | 0.57 |
| SMOTE + Class Weighting | **76.56%** | **64%** | **0.61** |
| Latest experiment without SMOTE | 74.22% | 47% | 0.51 |

### Key Findings

- The initial Random Forest achieved 75% accuracy but identified only 50% of diabetes-positive observations.
- SMOTE combined with PCA improved minority-class recall but reduced accuracy.
- Removing PCA while retaining SMOTE improved accuracy without reducing minority-class recall.
- The combination of SMOTE and class weighting produced the strongest reported performance.
- The experiments demonstrated the importance of evaluating precision, recall, and F1-score rather than accuracy alone.
These results describe the observed experiments and do not establish clinical effectiveness or guarantee similar performance on new datasets.


## Best Observed Model

**Random Forest with SMOTE and Class Weighting**

### Performance Metrics

| Metric | Score |
|---|---:|
| Accuracy | 76.56% |
| Class 1 Precision | 57% |
| Class 1 Recall | 64% |
| Class 1 F1-Score | 0.61 |
| Macro F1-Score | 0.72 |

### Confusion Matrix

| Actual / Predicted | Class 0 | Class 1 |
|---|---:|---:|
| Class 0 | 75 | 17 |
| Class 1 | 13 | 23 |

Assuming Class 1 represents diabetes:
- **True Positives:** 23
- **True Negatives:** 75
- **False Positives:** 17
- **False Negatives:** 13

The model correctly identified 23 of the 36 diabetes-positive observations in the test set.
However, it missed 13 diabetes-positive observations, demonstrating the need for further evaluation.

## Key Lessons Learned

### 1. Accuracy Is Not Enough

The dataset contained more Class 0 observations than Class 1 observations.
Consequently, accuracy alone was not sufficient to assess minority-class performance.

### 2. Class Imbalance Matters
Experiments involving SMOTE and class weighting produced different precision-recall trade-offs.

### 3. PCA Does Not Always Improve Performance

Removing PCA improved the observed results compared with the SMOTE + PCA configuration.
This suggests that dimensionality reduction was not beneficial under the tested settings.

### 4. False Negatives Are Important

For a potential diabetes screening application, failing to identify diabetes-positive observations could be consequential.
Sensitivity should therefore be evaluated alongside specificity, precision, and other relevant metrics.

### 5. Model Selection Requires Validation

The strongest observed model is not automatically suitable for deployment.
Further cross-validation, independent testing, and clinical evaluation would be required.

### 4. Install Dependencies
Run:
`python -m pip install -r requirements.txt`

### 5. Run the Project
Open the project's in the notebook folder Jupyter Notebook and execute the analysis and modeling cells in order.
Ensure that the required dataset is available at the path expected by the notebook.


### Future Improvements

Planned areas for further investigation include:
- Stratified cross-validation
- Hyperparameter tuning
- Classification threshold optimization
- ROC-AUC and precision-recall evaluation
- Probability calibration
- Comparison of SMOTE and class weighting independently
- Improved missing-value handling
- Data leakage checks
- Independent validation using unseen data
- Model interpretability


## Project Limitations

- The reported test set contains only 36 diabetes-positive observations.
- Some configurations may have been compared using the same test set.
- The contribution of SMOTE and class weighting has not been independently established.
- Generalization to other populations has not been demonstrated.
- The model has not undergone clinical validation.

**This model must not be used to diagnose diabetes or replace professional medical testing.**


## Conclusion

This project demonstrates an experimental machine learning workflow for diabetes classification.
Logistic Regression and Random Forest were evaluated alongside different preprocessing and class imbalance techniques.
Among the reported experiments, Random Forest with SMOTE and class weighting achieved the strongest observed performance, with 76.56% accuracy and approximately 64% recall for diabetes-positive observations.
The project highlights the importance of understanding classification errors, evaluating imbalanced datasets, and making model-selection decisions based on the intended application rather than accuracy alone.

Further validation is required before drawing conclusions about real-world reliability.