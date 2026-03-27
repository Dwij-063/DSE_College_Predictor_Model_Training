import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Load datasets
df1 = pd.read_csv("data/cap_round1.csv")
df2 = pd.read_csv("data/cap_round2.csv")

df1["CAP_Round"] = 1
df2["CAP_Round"] = 2

df = pd.concat([df1, df2], ignore_index=True)

# Clean
df = df.dropna()

# Rename columns
df.rename(columns={
    "College Name": "College",
    "Course": "Branch"
}, inplace=True)

# Encode
le_branch = LabelEncoder()
le_category = LabelEncoder()
le_college = LabelEncoder()

df["Branch"] = le_branch.fit_transform(df["Branch"])
df["Category"] = le_category.fit_transform(df["Category"])
df["College"] = le_college.fit_transform(df["College"])

# Features & target
X = df[["Percentage", "Branch", "Category", "CAP_Round"]]
y = df["College"]

# Train model
model = DecisionTreeClassifier(max_depth=10, random_state=42)
model.fit(X, y)

# print(le_college.inverse_transform([81, 82, 83, 84, 85, 86, 87, 88, 89, 90]))

# Save model
pickle.dump(model, open("saved_model/dt_model.pkl", "wb"))

# Save encoders
pickle.dump({
    "branch": le_branch,
    "category": le_category,
    "college": le_college
}, open("saved_model/encoders.pkl", "wb"))

print("✅ Model trained successfully")