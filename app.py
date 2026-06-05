from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle

app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ML Service Running"
    })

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
        # ==============================
# 🔥 DYNAMIC FILE PATH HANDLING
# ==============================

        if str(year).lower() == "combine":
            model_path = f"saved_model/dt_model_combine_cap_round_{round_no}.pkl"
            encoder_path = f"saved_model/encoders_combine_cap_round_{round_no}.pkl"
            data_path = f"saved_model/cleaned_data_combine_cap_round_{round_no}.csv"
        else:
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

        # ==============================
        # ✅ VALIDATION (Flexible)
        # ==============================
        if category not in le_category.classes_:
            return jsonify({
                "error": "Invalid category",
                "valid_categories": list(le_category.classes_)
            })

        if not any(branch.lower() in b.lower() for b in le_branch.classes_):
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

        # Try to map input branch to closest known branch for model
        matched_branch_for_model = next(
            (b for b in le_branch.classes_ if branch.lower() in b.lower()),
            le_branch.classes_[0]
        )

        input_df["Branch"] = le_branch.transform([matched_branch_for_model])
        input_df["Category"] = le_category.transform(input_df["Category"])

        pred = model.predict(input_df)
        predicted_college = le_college.inverse_transform(pred)[0]

        # ==============================
        # 📊 SMART FILTER RESULTS
        # ==============================
        STOPWORDS = ["engineering", "technology", "and", "&"]

        branch_keywords = [
            word for word in branch.lower().split()
            if word not in STOPWORDS
        ]

        matched_branches = [
            b for b in df["Branch"].str.lower().unique()
            if any(keyword in b for keyword in branch_keywords)
        ]

        all_colleges = df[
            (df["Branch"].str.lower().isin(matched_branches)) &
            (df["Category"] == category) &
            (df["Cutoff"] <= percentage)
        ]

        # ==============================
        # 🧠 REMOVE DUPLICATES (ONLY FOR COMBINE)
        # ==============================

        if str(year).lower() == "combine":
            all_colleges = (
                all_colleges
                .sort_values(by="Cutoff", ascending=False)
                .groupby(["College", "Branch", "Category"], as_index=False)
                .first()
            )
            all_colleges = all_colleges.sort_values(by="Cutoff", ascending=False)
        else:
            all_colleges = all_colleges.sort_values(by="Cutoff", ascending=False)

        # ==============================
        # 📦 RESPONSE
        # ==============================
        return jsonify({
            "predicted_college": predicted_college,
            "total_options": len(all_colleges),
            "colleges": all_colleges.to_dict(orient="records")
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)