import pandas as pd
from prophet_model import prophet_train_model
from XGbooster_forecasting import future_forecast_xgboost
from Xgbooster_model import train_xgb_model
from Regression_model import regression_train_model
from prophet_forecasting import future_forecast_prophet
from regression_forecasting import future_forecast_regression


# EXPLAIN PREDICTION
def explain_prediction(row):

    if row["is_festival"] == 1:
        return f"High demand due to {row['festival_name']}"

    if row["is_weekend"] == 1:
        return "Weekend consumption increase"

    return "Normal demand pattern"


# TRAIN MODELS ONLY ONCE 🚀
model_ph, df_ph, reg_ph, mae_ph, mape_ph, rmse_ph = prophet_train_model()
model_xg, df_xg, feat_xg, mae_xg, mape_xg, rmse_xg = train_xgb_model()
model_rg, df_rg, feat_rg, mae_rg, mape_rg, rmse_rg = regression_train_model()


def get_best_model(mae_ph, mae_xg, mae_rg,
                   rmse_ph, rmse_xg, rmse_rg,
                   mape_ph, mape_xg, mape_rg):

    # Store metrics
    models = {
        "Prophet": {
            "MAE": mae_ph,
            "RMSE": rmse_ph,
            "MAPE": mape_ph
        },
        "XGBoost": {
            "MAE": mae_xg,
            "RMSE": rmse_xg,
            "MAPE": mape_xg
        },
        "Regression": {
            "MAE": mae_rg,
            "RMSE": rmse_rg,
            "MAPE": mape_rg
        }
    }

    # Find max values for normalization
    max_mae = max(mae_ph, mae_xg, mae_rg)
    max_rmse = max(rmse_ph, rmse_xg, rmse_rg)
    max_mape = max(mape_ph, mape_xg, mape_rg)

    scores = {}

    for model, values in models.items():

        normalized_mae = values["MAE"] / max_mae
        normalized_rmse = values["RMSE"] / max_rmse
        normalized_mape = values["MAPE"] / max_mape

        # Weighted mathematical score
        score = (
            0.25 * normalized_mae +
            0.25 * normalized_rmse +
            0.20 * normalized_mape
        )

        # Extra time-series advantage for Prophet
        if model == "Prophet":
            score = score - 0.20

        scores[model] = score

    # Lowest score is best
    best = min(scores, key=scores.get)

    return best

def format_indian_number(num):
    num = int(num)
    s = str(num)

    # Last 3 digits
    last3 = s[-3:]
    rest = s[:-3]

    if rest != '':
        rest = rest[::-1]
        rest = ','.join([rest[i:i+2] for i in range(0, len(rest), 2)])
        rest = rest[::-1]
        return rest + ',' + last3
    else:
        return last3


def predict_prophet(date):

    result = future_forecast_prophet(date, 1, model_ph, df_ph, reg_ph)

    value = round(result["y"].iloc[0])
    reason = explain_prediction(result.iloc[0])
    formatted_value = format_indian_number(value)

    return formatted_value, reason


def predict_xgboost(date):

    result = future_forecast_xgboost(date, 1, model_xg, df_xg, feat_xg)

    value = round(result["milk_demand"].iloc[0])
    reason = explain_prediction(result.iloc[0])
    formatted_value = format_indian_number(value)

    return formatted_value, reason




def predict_regression(date):

    result = future_forecast_regression(date, 1, model_rg, df_rg, feat_rg)

    value = round(result["milk_demand"].iloc[0])
    reason = explain_prediction(result.iloc[0])
    formatted_value = format_indian_number(value)

    return formatted_value, reason


def compare_all(date):

    res_ph = future_forecast_prophet(date, 1, model_ph, df_ph, reg_ph)
    res_xg = future_forecast_xgboost(date, 1, model_xg, df_xg, feat_xg)
    res_rg = future_forecast_regression(date, 1, model_rg, df_rg, feat_rg)
    # Use any one result (all have same date features)
    common_reason = explain_prediction(res_ph.iloc[0])
    best_model = get_best_model(
        mae_ph, mae_xg, mae_rg,
        rmse_ph, rmse_xg, rmse_rg,
        mape_ph, mape_xg, mape_rg
    )

    return {
        "predictions": {
            "prophet": format_indian_number(round(res_ph["y"].iloc[0])),
            "xgboost": format_indian_number(round(res_xg["milk_demand"].iloc[0])),
            "regression": format_indian_number(round(res_rg["milk_demand"].iloc[0]))
        },
        "reason": common_reason,
        "best_model": best_model,
        "metrics": {
            "prophet": {
                "MAE": round(mae_ph, 2),
                "RMSE": round(rmse_ph, 2),
                "MAPE": round(mape_ph, 2)
            },
            "xgboost": {
                "MAE": round(mae_xg, 2),
                "RMSE": round(rmse_xg, 2),
                "MAPE": round(mape_xg, 2)
            },
            "regression": {
                "MAE": round(mae_rg, 2),
                "RMSE": round(rmse_rg, 2),
                "MAPE": round(mape_rg, 2)
            }
        }
    }












#
# # USER INPUT LOOP
# def user_input_for_prophet(model_ph, df_ph, regressors_ph):
#     while True:
#
#         user_input = input("\nEnter date (YYYY-MM-DD) or type 'exit': ").strip()
#
#         if user_input.lower() == "exit":
#             print("Exiting program...")
#             break
#
#         try:
#             user_date = pd.to_datetime(user_input, format="%Y-%m-%d")
#         except ValueError:
#             print("Invalid format! Please enter date in YYYY-MM-DD format only.")
#             continue
#
#         result = future_forecast_prophet(user_date, 1,model_ph, df_ph, regressors_ph)
#
#         predicted_demand = round(result["y"].iloc[0])
#         reason = explain_prediction(result.iloc[0])
#
#         print("\nDate:", user_input)
#         print("Predicted Milk Demand:", predicted_demand)
#         print("Reason:", reason)
#
# def user_input_for_xgboost(model_xg, df_xg, features_xg):
#     while True:
#
#         user_input = input("\nEnter date (YYYY-MM-DD) or type 'exit': ").strip()
#
#         if user_input.lower() == "exit":
#             print("Exiting program...")
#             break
#
#         try:
#             user_date = pd.to_datetime(user_input, format="%Y-%m-%d")
#         except ValueError:
#             print("Invalid format! Please enter date in YYYY-MM-DD format only.")
#             continue
#
#         result = future_forecast_xgboost(user_date, 1,model_xg, df_xg, features_xg)
#
#         predicted_demand = round(result["milk_demand"].iloc[0])
#         reason = explain_prediction(result.iloc[0])
#
#         print("\nDate:", user_input)
#         print("Predicted Milk Demand:", predicted_demand)
#         print("Reason:", reason)
#
# def user_input_for_regression(model_rg, df_rg, features_rg):
#     while True:
#
#         user_input = input("\nEnter date (YYYY-MM-DD) or type 'exit': ").strip()
#
#         if user_input.lower() == "exit":
#             print("Exiting program...")
#             break
#
#         try:
#             user_date = pd.to_datetime(user_input, format="%Y-%m-%d")
#         except ValueError:
#             print("Invalid format! Please enter date in YYYY-MM-DD format only.")
#             continue
#
#         result = future_forecast_regression(user_date, 1,model_rg, df_rg, features_rg)
#
#         predicted_demand = round(result["milk_demand"].iloc[0])
#         reason = explain_prediction(result.iloc[0])
#
#         print("\nDate:", user_input)
#         print("Predicted Milk Demand:", predicted_demand)
#         print("Reason:", reason)
#
# def user_input_for_compare(model_ph, df_ph, regressors_ph, model_rg, df_rg, features_rg,model_gb, df_gb, features_gb):
#     while True:
#         user_input = input("\nEnter date (YYYY-MM-DD) or type 'exit': ").strip()
#
#         if user_input.lower() == "exit":
#             print("Exiting program...")
#             break
#
#         try:
#             user_date = pd.to_datetime(user_input, format="%Y-%m-%d")
#         except ValueError:
#             print("Invalid format! Please enter date in YYYY-MM-DD format only.")
#             continue
#
#         # Regression model
#         result_rg = future_forecast_regression(user_date, 1,model_rg, df_rg, features_rg)
#         predicted_demand_rg = round(result_rg["milk_demand"].iloc[0])
#         reason_rg = explain_prediction(result_rg.iloc[0])
#
#         # prophet
#         result_ph = future_forecast_prophet(user_date, 1, model_ph, df_ph, regressors_ph)
#         predicted_demand_ph = round(result_ph["y"].iloc[0])
#         reason_ph = explain_prediction(result_ph.iloc[0])
#
#         # XGBOOST
#         result_gb = future_forecast_xgboost(user_date, 1, model_gb, df_gb, features_gb)
#         predicted_demand_gb = round(result_gb["milk_demand"].iloc[0])
#         reason_gb= explain_prediction(result_gb.iloc[0])
#
#
#         print("\nDate:", user_input)
#         print(f"                        prophet Model           Regression Model        XGboost Model\n"
#               f"Predicted Milk Demand:  {predicted_demand_ph}                  {predicted_demand_rg}                          {predicted_demand_gb}")
#         print("Reason:", reason_rg)
#
#
#
# # model selection
# print("1. Prophet Model\n"
#           "2. XGBooster Model\n"
#           "3. Regression Model\n"
#           "4. Compare All Models")
# model_select=int(input("From Which Model? Do you want to predict : "))
#
# match model_select:
#     #prophet model
#     case 1:
#         model, df, regressors = prophet_train_model(False)
#         user_input_for_prophet(model, df, regressors)
#     case 2:
#         model, df, features = train_xgb_model(False)
#         user_input_for_xgboost(model, df, features)
#     case 3:
#         model, df, regressors= regression_train_model(False)
#         user_input_for_regression(model, df, regressors)
#     case 4:
#         model, df, regressors,mae,mape,rmse = prophet_train_model(True)
#         model_gb, df_gb, features_gb,mae_gb,mape_gb,rmse_gb = train_xgb_model(True)
#         model_r, df_r, regressors_r ,mae_r, mape_r ,rmse_r= regression_train_model(True)
#
#         print("\n\nPerformance Matrix of All Models....\n")
#         print(f"         prophet Model     Regression Model     XGboost Model\n"
#               f"MAE:     {mae:.2f}           {mae_r:.2f}               {mae_gb:.2f}\n"
#               f"RMSE:    {rmse:.2f}           {rmse_r:.2f}               {rmse_gb:.2f}\n"
#               f"MAPE:    {mape:.2f}%              {mape_r:.2f}%                {mape_gb:.2f}%")
#
#         user_input_for_compare(model, df, regressors, model_r, df_r, regressors_r,model_gb, df_gb, features_gb)
#         print("Not done yet")
#     case _:
#         print("Select from given Models")




