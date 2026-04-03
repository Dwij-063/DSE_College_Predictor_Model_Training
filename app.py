from flask import Flask, request, jsonify
import pandas as pd
import pickle

app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        percentage = data["percentage"]
        branch = data["branch"]
        category = data["category"]
        round_no = data["round"]
        year = data["year"]

        # 🔥 DYNAMIC FILE PATHS
        model_path = f"saved_model/dt_model_cap_round_{round_no}_{year}.pkl"
        encoder_path = f"saved_model/encoders_cap_round_{round_no}_{year}.pkl"
        data_path = f"saved_model/cleaned_data_cap_round_{round_no}_{year}.csv"

        # Load dynamically
        model = pickle.load(open(model_path, "rb"))
        encoders = pickle.load(open(encoder_path, "rb"))
        df = pd.read_csv(data_path)

        le_branch = encoders["branch"]
        le_category = encoders["category"]
        le_college = encoders["college"]

        # Validate
        if category not in le_category.classes_:
            return jsonify({
                "error": "Invalid category",
                "valid_categories": list(le_category.classes_)
            })

        if branch not in le_branch.classes_:
            return jsonify({
                "error": "Invalid branch",
                "valid_branches": list(le_branch.classes_)
            })

        # ==============================
        # 🔮 MODEL PREDICTION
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
        # 📊 FILTER RESULTS
        # ==============================
        all_colleges = df[
            (df["Branch"] == branch) &
            (df["Category"] == category) &
            (df["Cutoff"] <= percentage)
        ]

        all_colleges = all_colleges.sort_values(by="Cutoff", ascending=False)

        return jsonify({
            "predicted_college": predicted_college,
            "total_options": len(all_colleges),
            "colleges": all_colleges.head(50).to_dict(orient="records")
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)