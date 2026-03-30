import pandas as pd
from main import (
    predict_prophet,
    predict_xgboost,
    predict_regression,
    compare_all
)

# Test Date
test_date = pd.to_datetime("2024-01-15")

print("\n🔹 SINGLE MODEL TEST\n")

# Prophet
val, reason = predict_prophet(test_date)
print("Prophet Prediction:", val)
print("Reason:", reason)

# XGBoost
val, reason = predict_xgboost(test_date)
print("\nXGBoost Prediction:", val)
print("Reason:", reason)

# Regression
val, reason = predict_regression(test_date)
print("\nRegression Prediction:", val)
print("Reason:", reason)

print("\n🔹 COMPARE ALL MODELS\n")

result = compare_all(test_date)

print("Predictions:", result["predictions"])

if "metrics" in result:
    print("\nPerformance:")
    for model, metrics in result["metrics"].items():
        print(model, metrics)