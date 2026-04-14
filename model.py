import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("car data.csv")

# Remove missing values
df.dropna(inplace=True)

# Drop unnecessary column if exists
if "Car_Name" in df.columns:
    df.drop("Car_Name", axis=1, inplace=True)

# -------------------------------
# 2. Convert Categorical → Numeric
# -------------------------------
df = pd.get_dummies(df, drop_first=True)

# -------------------------------
# 3. Features & Target
# -------------------------------
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

print("Features used for training:\n", X.columns)

# -------------------------------
# 4. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# 5. Train Model (Best Choice)
# -------------------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# 6. Evaluate Model
# -------------------------------
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

print(f"\nModel R² Score: {round(r2, 3)}")

# -------------------------------
# 7. Save Model + Columns
# -------------------------------
with open("car_price_model.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "columns": X.columns.tolist()
    }, f)

print("\n✅ Model saved as car_price_model.pkl")