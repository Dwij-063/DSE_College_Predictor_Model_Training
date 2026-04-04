import pandas as pd

# Load your combine dataset
df = pd.read_csv("saved_model/cleaned_data_combine_cap_round_1.csv")
print(df.columns)
# Get unique categories
unique_categories = sorted(df["Branch"].dropna().unique())

print("Total Course:", len(unique_categories))
print(unique_categories)