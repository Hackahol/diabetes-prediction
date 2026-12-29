from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from train import X_test

models_dir = Path(__file__).resolve().parent.parent / "models"
logistic_regression_model = joblib.load(models_dir / "logistic_regression_model.pkl")
random_forest_model = joblib.load(models_dir / "random_forest_model.pkl")

lr_model = logistic_regression_model
rf_model = random_forest_model
lr_predictions = lr_model.predict(X_test)
rf_predictions = rf_model.predict(X_test) 



