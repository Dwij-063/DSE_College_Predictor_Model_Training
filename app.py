from flask import Flask, request, jsonify
import pandas as pd
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("saved_model/dt_model_cap_round_1_2025.pkl", "rb"))
encoders = pickle.load(open("saved_model/encoders_cap_round_1_2025.pkl", "rb"))

le_branch = encoders["branch"]
le_category = encoders["category"]
le_college = encoders["college"]

# Load dataset
df = pd.read_csv("saved_model/cleaned_data_cap_round_1_2025.csv")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        percentage = data["percentage"]
        branch = data["branch"]
        category = data["category"]

        # ✅ Validate category
        if category not in le_category.classes_:
            return jsonify({
                "error": "Invalid category",
                "valid_categories": list(le_category.classes_)
            })

        # ✅ Validate branch
        if branch not in le_branch.classes_:
            return jsonify({
                "error": "Invalid branch",
                "valid_branches": list(le_branch.classes_)
            })

        # ==============================
        # 🔮 STEP 1: MODEL PREDICTION
        # ==============================
        input_df = pd.DataFrame([{
            "Cutoff": percentage,
            "Branch": branch,
            "Category": category
        }])

        input_df["Branch"] = le_branch.transform(input_df["Branch"])
        input_df["Category"] = le_category.transform(input_df["Category"])

        pred = model.predict(input_df)
        predicted_college = le_college.inverse_transform(pred)[0]

        # ==============================
        # 📊 STEP 2: ALL COLLEGES (<= %)
        # ==============================
        all_colleges = df[
            (df["Branch"] == branch) &
            (df["Category"] == category) &
            (df["Cutoff"] <= percentage)
        ]

        # Sort best → lowest
        all_colleges = all_colleges.sort_values(by="Cutoff", ascending=False)

        # Limit results (optional)
        all_colleges = all_colleges.head(50)

        return jsonify({
            "predicted_college": predicted_college,
            "total_options": len(all_colleges),
            "colleges": all_colleges.to_dict(orient="records")
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)