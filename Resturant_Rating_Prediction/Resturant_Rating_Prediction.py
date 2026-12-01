# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("Dataset .csv")

print("Dataset loaded successfully!")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nFirst 5 rows:")
print(df.head())

# ============================================================
# 3. CHECK DATASET
# ============================================================

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# 4. SELECT TARGET
# ============================================================

y = df["Aggregate rating"]

X = df.drop([
    "Restaurant ID",
    "Restaurant Name",
    "Aggregate rating",
    "Rating color",
    "Rating text"
], axis=1)

print("\nTarget variable: Aggregate rating")

print("\nSelected Features:")
print(X.columns.tolist())

# ============================================================
# 5. PREPROCESS DATA
# ============================================================

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)


numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])


categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\nPreprocessing completed!")

# ============================================================
# 6. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# ============================================================
# 7. DECISION TREE MODEL
# ============================================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=42
    ))
])

print("\nDecision Tree Regression model created!")

# ============================================================
# 8. TRAIN MODEL
# ============================================================

model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# ============================================================
# 9. PREDICT RATING
# ============================================================

y_pred = model.predict(X_test)

print("\nPrediction completed!")

print("\nFirst 10 Predicted Ratings:")
print(np.round(y_pred[:10], 2))

# ============================================================
# 10. MODEL EVALUATION
# ============================================================

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print("Mean Squared Error (MSE):", round(mse, 4))
print("Root Mean Squared Error (RMSE):", round(rmse, 4))
print("R-Squared (R²):", round(r2, 4))

# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = model.named_steps[
    "regressor"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(feature_importance.head(15))

# ============================================================
# 12. GRAPHS
# ============================================================

top_features = feature_importance.head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 15 Features Influencing Restaurant Ratings")

plt.tight_layout()
plt.show()

# Actual vs Predicted Ratings

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted Restaurant Ratings")

plt.tight_layout()
plt.show()

# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

results = pd.DataFrame({
    "Actual Rating": y_test.values,
    "Predicted Rating": np.round(y_pred, 2)
})

print("\n========== SAMPLE PREDICTIONS ==========")
print(results.head(20))