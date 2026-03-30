import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "TrainingData.csv")

def prophet_train_model():

    df = pd.read_csv(file_path)

    df = df.rename(columns={
        "date": "ds",
        "milk_demand": "y"
    })

    df["ds"] = pd.to_datetime(df["ds"])

    regressors = [
        "is_weekend",
        "is_festival",
        "festival_impact_pct",
        "lag_1",
        "lag_7",
    ]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True
    )

    for reg in regressors:
        model.add_regressor(reg)

    model.fit(df[["ds", "y"] + regressors])

    forecast = model.predict(df[["ds"] + regressors])

    y_true = df["y"]
    y_pred = forecast["yhat"]

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return model, df, regressors, mae, mape, rmse