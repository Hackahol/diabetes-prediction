import pandas as pd
from sklearn.preprocessing import  StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from preprocess import clean_data
import joblib



data = input("Enter the path to the dataset: ")
y = input("Enter the name of the target variable: ")
dt = pd.read_csv(data)
data, X, Y = clean_data(dt, y)


def standardize_and_reduce(X):
        Ss = StandardScaler()
        standardized_X = Ss.fit_transform(X)
        X_s = pd.DataFrame(standardized_X, columns=X.columns)
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X_s)
        X_red = pd.DataFrame(X_pca, columns=['X', 'Y', 'Z'])
        return X_red



def train_models(X_resampled, Y_resampled):
        lr = LogisticRegression()
        lr_trained = lr.fit(X_resampled, Y_resampled) 
        rf = RandomForestClassifier(
                 class_weight="balanced",
                    n_estimators=200,
                    random_state=42
        )
        rf_trained = rf.fit(X_resampled, Y_resampled) 
        return lr_trained, rf_trained




X_red = standardize_and_reduce(X)
X_train, X_test, Y_train, Y_test = train_test_split(X_red, Y, test_size=0.2, random_state=42, stratify=Y
)   


smote = SMOTE(
    random_state=42
)
X_resampled, Y_resampled = smote.fit_resample(
    X_train, Y_train
)
lr_trained, rf_trained = train_models(X_resampled, Y_resampled)


joblib.dump(lr_trained, 'models/logistic_regression_model.pkl')
joblib.dump(rf_trained, 'models/random_forest_model.pkl')   


