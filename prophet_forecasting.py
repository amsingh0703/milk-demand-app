import pandas as pd
from Festival_engine import load_festival_calendar

def future_forecast_prophet(start_date, days,model, df, regressors):

    history = df.copy()
    predictions = []

    future_dates = pd.date_range(start=start_date, periods=days)

    for date in future_dates:

        new_row = {}
        new_row["ds"] = date
        new_row["day_of_week"] = date.dayofweek
        new_row["month"] = date.month
        new_row["is_weekend"] = 1 if date.dayofweek in [5, 6] else 0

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

        # Lag Features
        new_row["lag_1"] = history["y"].iloc[-1]
        new_row["lag_7"] = history["y"].iloc[-7] if len(history) >= 7 else history["y"].iloc[-1]

        temp_df = pd.DataFrame([new_row])

        forecast = model.predict(temp_df[["ds"] + regressors])
        predicted_value = forecast["yhat"].values[0]

        new_row["y"] = predicted_value


        history = pd.concat([history, pd.DataFrame([new_row])])
        predictions.append(new_row)

    return pd.DataFrame(predictions)