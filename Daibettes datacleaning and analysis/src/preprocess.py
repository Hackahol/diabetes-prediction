import numpy as np
import pandas as pd
from pathlib import Path

data_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
def clean_data(data, y):
                data = data.drop_duplicates()
                data = data.dropna()
                column = data.columns
                for col in column:
                    q1, q3 = np.percentile(data[col], [25, 75])
                    iqr = q3 - q1
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    data = data[(data[col] >= lower) & (data[col] <= upper)]
                X = data.drop(y, axis=1)
                Y = data[y]
                data.to_csv(data_dir / "cleaned_diabetes.csv", index=False)
                return data, X, Y






