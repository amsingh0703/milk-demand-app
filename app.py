from flask import Flask, render_template, request
import pandas as pd
from main import predict_prophet, predict_xgboost, predict_regression, compare_all
import os

app = Flask(__name__)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        model = request.form['model']
        date = pd.to_datetime(request.form['date'])

        # 🔹 SINGLE MODEL
        if model == "prophet":
            value, reason = predict_prophet(date)
            return render_template(
                'index.html',
                value=value,
                reason=reason,
                selected_date=date.strftime("%d-%m-%Y")
            )

        elif model == "xgboost":
            value, reason = predict_xgboost(date)
            return render_template(
                'index.html',
                value=value,
                reason=reason,
                selected_date=date.strftime("%d-%m-%Y")
            )

        elif model == "regression":
            value, reason = predict_regression(date)
            return render_template(
                'index.html',
                value=value,
                reason=reason,
                selected_date=date.strftime("%d-%m-%Y")
            )

        # 🔥 COMPARE MODE
        elif model == "compare":
            result = compare_all(date)
            return render_template(
                'index.html',
                compare=result,
                selected_date=date.strftime("%d-%m-%Y")
            )

    except ValueError as e:
    #   SHOW ERROR IN UI
        return render_template('index.html', error=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)