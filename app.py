from flask import Flask, request, jsonify
import pandas as pd
from model.predictor import predict_colleges

app = Flask(__name__)

# Load dataset
df1 = pd.read_csv("data/cap_round1.csv")
df2 = pd.read_csv("data/cap_round2.csv")

df1["CAP_Round"] = 1
df2["CAP_Round"] = 2

df = pd.concat([df1, df2], ignore_index=True)


@app.route("/")
def home():
    return "College Predictor API Running 🚀"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    result = predict_colleges(
        df,
        float(data["percentage"]),
        data["branch"],
        data["category"],
        int(data["cap_round"])
    )

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)