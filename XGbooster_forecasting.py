import pandas as pd
from Festival_engine import load_festival_calendar



#model training

def future_forecast_xgboost(start_date, days,model,df,features):

    history = df.copy()
    predictions = []

    future_dates = pd.date_range(start=start_date, periods=days)

    for date in future_dates:

        new_row = {}

        new_row["date"] = date
        new_row["is_weekend"] = 1 if date.dayofweek in [5, 6] else 0

        # Festival Logic
        festival_calendar = load_festival_calendar(date.year)
        date_str = str(date.date())

        if date_str in festival_calendar:
            new_row["is_festival"] = 1
            new_row["festival_name"] = festival_calendar[date_str][0]
            new_row["festival_impact_pct"] = festival_calendar[date_str][1]
        else:
            new_row["is_festival"] = 0
            new_row["festival_name"] = "No Festival"
            new_row["festival_impact_pct"] = 0

        # 🔥 Lag Features
        new_row["lag_1"] = history["milk_demand"].iloc[-1]
        new_row["lag_7"] = history["milk_demand"].iloc[-7] if len(history) >= 7 else history["milk_demand"].iloc[-1]

        temp_df = pd.DataFrame([new_row])

        # Predict using XGBoost
        predicted_value = model.predict(temp_df[features])[0]

        new_row["milk_demand"] = predicted_value

        history = pd.concat([history, pd.DataFrame([new_row])])
        predictions.append(new_row)

    return pd.DataFrame(predictions)