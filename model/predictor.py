import pickle
import numpy as np

# Load model
model = pickle.load(open("saved_model/dt_model.pkl", "rb"))
encoders = pickle.load(open("saved_model/encoders.pkl", "rb"))

le_branch = encoders["branch"]
le_category = encoders["category"]
le_college = encoders["college"]


# 🎯 Categorize college
def categorize(cutoff, user_percentage):
    diff = user_percentage - cutoff

    if diff >= 5:
        return "Safe"
    elif diff >= 2:
        return "Target"
    else:
        return "Dream"


def predict_colleges(df, percentage, branch, category, cap_round):

    # Copy dataframe
    df = df.copy()

    # Rename columns
    df.rename(columns={
        "College Name": "College",
        "Course": "Branch"
    }, inplace=True)

    # Normalize input
    branch = branch.strip()
    category = category.strip().upper()

    # Category mapping
    category_map = {
        "OPEN": "GOPEN",
        "OBC": "GOBC",
        "SC": "GSC",
        "ST": "GST",
        "EWS": "EWS"
    }

    category = category_map.get(category, category)

    # Validate
    if branch not in le_branch.classes_:
        return [{"error": f"Invalid branch"}]

    if category not in le_category.classes_:
        return [{"error": f"Invalid category"}]

    # Encode
    branch_enc = le_branch.transform([branch])[0]
    category_enc = le_category.transform([category])[0]

    # Predict probabilities
    probs = model.predict_proba([
        [percentage, branch_enc, category_enc, cap_round]
    ])[0]

    # 🔥 ALL colleges
    # top_indices = np.argsort(probs)[-130:][::-1]
    top_indices = np.argsort(probs)[::-1]
    colleges = le_college.inverse_transform(top_indices)

    result = []

    for col in colleges:
        subset = df[
            (df["College"] == col) &
            (df["Branch"] == branch) &
            (df["Category"] == category) &
            (df["CAP_Round"] == cap_round)
        ]

        if not subset.empty:
            row = subset.iloc[0]

            # ✅ Filter by cutoff
            if row["Percentage"] <= percentage:

                result.append({
                    "College": row["College"],
                    "Branch": row["Branch"],
                    "Category": row["Category"],
                    "Cutoff": float(row["Percentage"]),
                    "Type": categorize(row["Percentage"], percentage)
                })

    # Sort best first
    result = sorted(result, key=lambda x: x["Cutoff"], reverse=True)

    # ✅ Return ALL
    return result