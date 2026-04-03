import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# Load dataset
df = pd.read_csv("data/Combine cap round 2.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("Original Columns:", df.columns)

# Rename columns
df = df.rename(columns={
    "Institute Code": "Institute",
    "College Name": "College",
    "Course": "Branch",
    "Category": "Category",
    "Percentage": "Cutoff"
})

print("Renamed Columns:", df.columns)

# Drop missing values
df = df.dropna()

# Features & target
X = df[["Cutoff", "Branch", "Category"]]
y = df["College"]

# Encoding
le_branch = LabelEncoder()
le_category = LabelEncoder()
le_college = LabelEncoder()

X["Branch"] = le_branch.fit_transform(X["Branch"])
X["Category"] = le_category.fit_transform(X["Category"])

y = le_college.fit_transform(y)

# Train Decision Tree
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=12,
    random_state=42
)

model.fit(X, y)

print("✅ Model trained successfully!")

# Create folder
os.makedirs("saved_model", exist_ok=True)

# Save model
pickle.dump(model, open("saved_model/dt_model_combine_cap_round_2.pkl", "wb"))

# Save encoders
encoders = {
    "branch": le_branch,
    "category": le_category,
    "college": le_college
}

pickle.dump(encoders, open("saved_model/encoders_combine_cap_round_2.pkl", "wb"))

# Save cleaned dataset
df.to_csv("saved_model/cleaned_data_combine_cap_round_2.csv", index=False)

print("✅ Model + encoders + data saved!")