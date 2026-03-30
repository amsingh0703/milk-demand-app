import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "TrainingData.csv")




def regression_train_model():

    # =========================
    # LOAD DATA
    # =========================
    df = pd.read_csv(file_path)

    # Convert date column
    df["date"] = pd.to_datetime(df["date"])

    # Sort for time series
    df = df.sort_values("date")

    # =========================
    # FEATURES & TARGET
    # =========================
    features = [
        "is_weekend",
        "is_festival",
        "festival_impact_pct",
        "lag_1",
        "lag_7"
    ]

    X = df[features]
    y = df["milk_demand"]

    # =========================
    # TRAIN-TEST SPLIT (80-20)
    # =========================
    split_index = int(len(df) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    # =========================
    # MODEL TRAINING
    # =========================
    model = LinearRegression()
    model.fit(X_train, y_train)

    # =========================
    # PREDICTION
    # =========================
    y_pred = model.predict(X_test)

    # =========================
    # PERFORMANCE METRICS
    # =========================
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    # =========================
    # RETURN EVERYTHING
    # =========================
    return model, df, features, mae, mape, rmse