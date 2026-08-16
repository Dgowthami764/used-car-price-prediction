import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/car_data.csv", index_col=0)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. BASIC DATA CLEANING
# ============================================================

# Remove rows where the target value is missing
df = df.dropna(subset=["selling_price"])

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing numerical values with the median
numerical_columns = [
    "vehicle_age",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with the most frequent value
categorical_columns = [
    "brand",
    "model",
    "seller_type",
    "fuel_type",
    "transmission_type"
]

for column in categorical_columns:
    df[column] = df[column].fillna(df[column].mode()[0])


print("\nDataset shape after cleaning:", df.shape)


# ============================================================
# 3. SELECT FEATURES AND TARGET
# ============================================================

feature_columns = [
    "brand",
    "model",
    "vehicle_age",
    "km_driven",
    "seller_type",
    "fuel_type",
    "transmission_type",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

target_column = "selling_price"

X = df[feature_columns]
y = df[target_column]


# ============================================================
# 4. ENCODE CATEGORICAL FEATURES
# ============================================================

categorical_columns = [
    "brand",
    "model",
    "seller_type",
    "fuel_type",
    "transmission_type"
]

numerical_columns = [
    "vehicle_age",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

encoded_data = encoder.fit_transform(X[categorical_columns])

encoded_df = pd.DataFrame(
    encoded_data,
    columns=encoder.get_feature_names_out(categorical_columns),
    index=X.index
)

numerical_df = X[numerical_columns].copy()

# Combine numerical and encoded categorical features
final_X = pd.concat(
    [numerical_df, encoded_df],
    axis=1
)

feature_names = final_X.columns.tolist()

print("\nFinal feature shape:", final_X.shape)


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    final_X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ============================================================
# 6. LINEAR REGRESSION
# ============================================================

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

linear_mae = mean_absolute_error(
    y_test,
    linear_predictions
)

linear_r2 = r2_score(
    y_test,
    linear_predictions
)

print("\n==============================")
print("LINEAR REGRESSION")
print("==============================")
print("MAE:", linear_mae)
print("R2 Score:", linear_r2)


# ============================================================
# 7. RANDOM FOREST REGRESSION
# ============================================================

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(
    X_train,
    y_train
)

random_forest_predictions = random_forest_model.predict(
    X_test
)

random_forest_mae = mean_absolute_error(
    y_test,
    random_forest_predictions
)

random_forest_r2 = r2_score(
    y_test,
    random_forest_predictions
)

print("\n==============================")
print("RANDOM FOREST REGRESSION")
print("==============================")
print("MAE:", random_forest_mae)
print("R2 Score:", random_forest_r2)


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(
    f"Linear Regression  -> MAE: {linear_mae:.2f}, "
    f"R2: {linear_r2:.4f}"
)

print(
    f"Random Forest      -> MAE: {random_forest_mae:.2f}, "
    f"R2: {random_forest_r2:.4f}"
)


# ============================================================
# 9. SELECT RANDOM FOREST AS FINAL MODEL
# ============================================================

final_model = random_forest_model

print("\nFinal model selected: Random Forest Regression")


# ============================================================
# 10. SAVE MODEL FILES
# ============================================================

joblib.dump(
    final_model,
    "model/random_forest_model.pkl"
)

joblib.dump(
    encoder,
    "model/encoder.pkl"
)

joblib.dump(
    feature_names,
    "model/feature_names.pkl"
)

print("\n==============================")
print("MODEL FILES SAVED")
print("==============================")
print("model/random_forest_model.pkl")
print("model/encoder.pkl")
print("model/feature_names.pkl")


# ============================================================
# 11. SIMPLE ACTUAL VS PREDICTED VISUALIZATION
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    random_forest_predictions,
    alpha=0.5
)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Random Forest: Actual vs Predicted Prices")

plt.tight_layout()
plt.show()


print("\nTraining completed successfully!")
