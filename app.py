from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/credit_model.pkl")


@app.route("/")
def home():
    return "Credit Scoring Model API Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    age = data["Age"]
    income = data["Income"]
    debt = data["Debt"]
    credit_history = data["Credit_History"]
    loan_amount = data["Loan_Amount"]
    payment_history = data["Payment_History"]

    debt_income_ratio = debt / income

    df = pd.DataFrame(
        [
            {
                "Age": age,
                "Income": income,
                "Debt": debt,
                "Credit_History": credit_history,
                "Loan_Amount": loan_amount,
                "Payment_History": payment_history,
                "Debt_Income_Ratio": debt_income_ratio,
            }
        ]
    )

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return jsonify(
        {
            "Prediction": int(prediction),
            "Probability": float(probability),
        }
    )


if __name__ == "__main__":
 app.run(debug=True)