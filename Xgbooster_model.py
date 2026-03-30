import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "TrainingData.csv")


def train_xgb_model():

    # Load Data
    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["date"])

    # Sort by date (IMPORTANT for time series)
    df = df.sort_values("date")

    # Features and Target
    features = [
        "is_weekend",
        "is_festival",
        "festival_impact_pct",
        "lag_1",
        "lag_7",
    ]

    X = df[features]
    y = df["milk_demand"]

    # Train-Test Split (80-20)
    split_index = int(len(df) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    # Model
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    return model, df, features, mae, mape, rmse