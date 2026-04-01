import pandas as pd
import pickle

# Load model & encoders
model = pickle.load(open("saved_model/dt_model_cap_round_1_2025.pkl", "rb"))
encoders = pickle.load(open("saved_model/encoders_cap_round_1_2025.pkl", "rb"))

le_branch = encoders["branch"]
le_category = encoders["category"]
le_college = encoders["college"]

# Load dataset
df = pd.read_csv("saved_model/cleaned_data_cap_round_1_2025.csv")

# VALID CATEGORY LIST
VALID_CATEGORIES = [
    'GOPEN', 'GSC', 'GNTB', 'GOBC', 'LOPEN', 'LST',
    'LOBC', 'EWS', 'GST', 'GNTA', 'LSC', 'GNTC',
    'LNTA', 'PWD-O', 'LNTC', 'LNTD', 'DEF-O', 'LNTB',
    'GNTD', 'MI', 'PWDR-SC', 'PWDR-OBC', 'DEFR-OBC'
]

print("\nAvailable Categories:", VALID_CATEGORIES)

# USER INPUT
percentage = 85
branch = "Computer Engineering"
category = "GOPEN"

# Validate input
if category not in le_category.classes_:
    print("\n❌ Invalid category!")
    print("Valid:", list(le_category.classes_))
    exit()

if branch not in le_branch.classes_:
    print("\n❌ Invalid branch!")
    print("Valid:", list(le_branch.classes_))
    exit()

# Prepare input
input_df = pd.DataFrame([{
    "Cutoff": percentage,
    "Branch": branch,
    "Category": category
}])

# Encode
input_df["Branch"] = le_branch.transform(input_df["Branch"])
input_df["Category"] = le_category.transform(input_df["Category"])

# Predict
pred = model.predict(input_df)
college_name = le_college.inverse_transform(pred)[0]

print("\n🎯 Predicted College:", college_name)

# Fetch matching results
result = df[
    (df["College"] == college_name) &
    (df["Branch"] == branch) &
    (df["Category"] == category) &
    (df["Cutoff"] <= percentage)
]

print("\n📊 Matching Colleges:")
print(result.head(10))