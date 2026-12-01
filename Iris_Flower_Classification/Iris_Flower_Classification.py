# ============================================================
# IRIS FLOWER CLASSIFICATION USING MACHINE LEARNING
# ============================================================
#
# Objective:
# Classify an Iris flower into:
# 1. Setosa
# 2. Versicolor
# 3. Virginica
#
# Models Used:
# 1. Logistic Regression
# 2. K-Nearest Neighbours (KNN)
# 3. Decision Tree
#
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.neighbors import KNeighborsClassifier

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 2. CREATE PLOTS FOLDER
# ============================================================

# This folder will store all generated graphs.

os.makedirs("plots", exist_ok=True)

print("=" * 70)
print("IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 70)


# ============================================================
# 3. LOAD IRIS DATASET
# ============================================================

print("\n[1] Loading Iris dataset...")

iris = load_iris()

print("Dataset loaded successfully!")


# ============================================================
# 4. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add species column
df["species"] = iris.target

# Convert numerical target into species names
df["species"] = df["species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})


# ============================================================
# 5. DISPLAY FIRST FIVE ROWS
# ============================================================

print("\n[2] First five rows of dataset:")

print(df.head())


# ============================================================
# 6. DATASET SHAPE
# ============================================================

print("\n[3] Dataset Shape:")

print(df.shape)

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


# ============================================================
# 7. DATA TYPES
# ============================================================

print("\n[4] Data Types:")

print(df.dtypes)


# ============================================================
# 8. DATASET INFORMATION
# ============================================================

print("\n[5] Dataset Information:")

df.info()


# ============================================================
# 9. CHECK MISSING VALUES
# ============================================================

print("\n[6] Missing Values:")

missing_values = df.isnull().sum()

print(missing_values)

if missing_values.sum() == 0:
    print("No missing values found!")
else:
    print("Missing values are present.")


# ============================================================
# 10. DESCRIPTIVE STATISTICS
# ============================================================

print("\n[7] Descriptive Statistics:")

print(df.describe())


# ============================================================
# 11. SPECIES DISTRIBUTION
# ============================================================

print("\n[8] Species Distribution:")

print(df["species"].value_counts())


# ============================================================
# 12. SPECIES DISTRIBUTION PLOT
# ============================================================

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="species"
)

plt.title("Number of Samples in Each Iris Species")

plt.xlabel("Species")

plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    "plots/species_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 13. PAIRPLOT
# ============================================================

print("\n[9] Creating Pairplot...")

pairplot = sns.pairplot(
    df,
    hue="species",
    diag_kind="hist"
)

pairplot.fig.suptitle(
    "Iris Flower Feature Pairplot",
    y=1.02
)

pairplot.savefig(
    "plots/pairplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 14. BOX PLOTS
# ============================================================

print("\n[10] Creating Box Plots...")

features = iris.feature_names

plt.figure(figsize=(14, 10))

for i, feature in enumerate(features, 1):

    plt.subplot(2, 2, i)

    sns.boxplot(
        data=df,
        x="species",
        y=feature
    )

    plt.title(f"Box Plot - {feature}")

    plt.xlabel("Species")

    plt.ylabel(feature)


plt.tight_layout()

plt.savefig(
    "plots/boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 15. CORRELATION HEATMAP
# ============================================================

print("\n[11] Creating Correlation Heatmap...")

plt.figure(figsize=(8, 6))

correlation = df[iris.feature_names].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Iris Features")

plt.tight_layout()

plt.savefig(
    "plots/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 16. FEATURE SELECTION
# ============================================================

print("\n[12] Feature Selection:")

X = iris.data

y = iris.target

print("Features used:")

for feature in iris.feature_names:
    print("-", feature)

print("\nTarget classes:")

for target in iris.target_names:
    print("-", target)


# ============================================================
# 17. FEATURE SELECTION DISCUSSION
# ============================================================

print("\nFeature Selection Discussion:")

print("""
Based on the pairplot and box plots, petal length and petal width
are particularly discriminative features for separating the
three Iris species.

Sepal length and sepal width are also useful, but they show
more overlap between some species.

Therefore, petal measurements provide strong information for
Iris flower classification.
""")


# ============================================================
# 18. TRAIN-TEST SPLIT
# ============================================================

print("\n[13] Splitting dataset into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])

print("Testing samples:", X_test.shape[0])


# ============================================================
# 19. FEATURE SCALING
# ============================================================

print("\n[14] Scaling features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed!")


# ============================================================
# 20. LOGISTIC REGRESSION MODEL
# ============================================================

print("\n" + "=" * 70)

print("MODEL 1: LOGISTIC REGRESSION")

print("=" * 70)


logistic_model = LogisticRegression(
    max_iter=200
)

logistic_model.fit(
    X_train_scaled,
    y_train
)

logistic_predictions = logistic_model.predict(
    X_test_scaled
)


# Calculate accuracy

logistic_accuracy = accuracy_score(
    y_test,
    logistic_predictions
)

print(
    "\nLogistic Regression Accuracy:",
    f"{logistic_accuracy * 100:.2f}%"
)


# Classification report

print("\nLogistic Regression Classification Report:")

print(
    classification_report(
        y_test,
        logistic_predictions,
        target_names=iris.target_names
    )
)


# ============================================================
# 21. LOGISTIC REGRESSION CONFUSION MATRIX
# ============================================================

cm_logistic = confusion_matrix(
    y_test,
    logistic_predictions
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm_logistic,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Logistic Regression - Confusion Matrix")

plt.xlabel("Predicted Species")

plt.ylabel("Actual Species")

plt.tight_layout()

plt.savefig(
    "plots/confusion_matrix_logistic.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 22. K-NEAREST NEIGHBOURS MODEL
# ============================================================

print("\n" + "=" * 70)

print("MODEL 2: K-NEAREST NEIGHBOURS")

print("=" * 70)


knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(
    X_train_scaled,
    y_train
)

knn_predictions = knn_model.predict(
    X_test_scaled
)


# Calculate accuracy

knn_accuracy = accuracy_score(
    y_test,
    knn_predictions
)

print(
    "\nKNN Accuracy:",
    f"{knn_accuracy * 100:.2f}%"
)


# Classification report

print("\nKNN Classification Report:")

print(
    classification_report(
        y_test,
        knn_predictions,
        target_names=iris.target_names
    )
)


# ============================================================
# 23. KNN CONFUSION MATRIX
# ============================================================

cm_knn = confusion_matrix(
    y_test,
    knn_predictions
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm_knn,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("KNN - Confusion Matrix")

plt.xlabel("Predicted Species")

plt.ylabel("Actual Species")

plt.tight_layout()

plt.savefig(
    "plots/confusion_matrix_knn.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 24. DECISION TREE MODEL
# ============================================================

print("\n" + "=" * 70)

print("MODEL 3: DECISION TREE")

print("=" * 70)


decision_tree = DecisionTreeClassifier(
    random_state=42
)

decision_tree.fit(
    X_train,
    y_train
)

tree_predictions = decision_tree.predict(
    X_test
)


# Calculate accuracy

tree_accuracy = accuracy_score(
    y_test,
    tree_predictions
)

print(
    "\nDecision Tree Accuracy:",
    f"{tree_accuracy * 100:.2f}%"
)


# Classification report

print("\nDecision Tree Classification Report:")

print(
    classification_report(
        y_test,
        tree_predictions,
        target_names=iris.target_names
    )
)


# ============================================================
# 25. DECISION TREE CONFUSION MATRIX
# ============================================================

cm_tree = confusion_matrix(
    y_test,
    tree_predictions
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm_tree,
    annot=True,
    fmt="d",
    cmap="Oranges",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Decision Tree - Confusion Matrix")

plt.xlabel("Predicted Species")

plt.ylabel("Actual Species")

plt.tight_layout()

plt.savefig(
    "plots/confusion_matrix_decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 26. MODEL COMPARISON TABLE
# ============================================================

print("\n" + "=" * 70)

print("MODEL COMPARISON")

print("=" * 70)


model_results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "K-Nearest Neighbours",
        "Decision Tree"
    ],

    "Accuracy": [
        logistic_accuracy,
        knn_accuracy,
        tree_accuracy
    ]

})


# Convert accuracy to percentage

model_results["Accuracy (%)"] = (
    model_results["Accuracy"] * 100
)


print(
    model_results[
        ["Model", "Accuracy (%)"]
    ].to_string(index=False)
)


# ============================================================
# 27. MODEL ACCURACY GRAPH
# ============================================================

print("\n[15] Creating Model Accuracy Comparison Graph...")

plt.figure(figsize=(9, 6))

sns.barplot(
    data=model_results,
    x="Model",
    y="Accuracy (%)"
)

plt.title("Comparison of Model Accuracy")

plt.xlabel("Machine Learning Model")

plt.ylabel("Accuracy (%)")

plt.ylim(0, 105)

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "plots/model_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 28. IDENTIFY BEST MODEL
# ============================================================

best_model_row = model_results.loc[
    model_results["Accuracy"].idxmax()
]

best_model_name = best_model_row["Model"]

best_accuracy = best_model_row["Accuracy (%)"]


print("\n" + "=" * 70)

print("BEST PERFORMING MODEL")

print("=" * 70)

print(
    "Best Model:",
    best_model_name
)

print(
    "Test Accuracy:",
    f"{best_accuracy:.2f}%"
)

print("""
Justification:
The best-performing model is selected based on the highest
test-set accuracy among the three trained classifiers.
""")


# ============================================================
# 29. DECISION TREE FEATURE IMPORTANCE
# ============================================================

print("\n[16] Decision Tree Feature Importance:")

feature_importance = pd.DataFrame({

    "Feature": iris.feature_names,

    "Importance": decision_tree.feature_importances_

})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)


# ============================================================
# 30. FEATURE IMPORTANCE GRAPH
# ============================================================

plt.figure(figsize=(9, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Decision Tree Feature Importance")

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    "plots/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 31. SAMPLE FLOWER PREDICTION
# ============================================================

print("\n" + "=" * 70)

print("SAMPLE FLOWER PREDICTION")

print("=" * 70)


# Example flower measurements:
# Sepal Length = 5.1
# Sepal Width  = 3.5
# Petal Length = 1.4
# Petal Width  = 0.2

sample = np.array([
    [5.1, 3.5, 1.4, 0.2]
])


# Scale the sample

sample_scaled = scaler.transform(
    sample
)


# Predict using Logistic Regression

sample_prediction = logistic_model.predict(
    sample_scaled
)


predicted_species = iris.target_names[
    sample_prediction[0]
]


print(
    "Sample Measurements:",
    sample[0]
)

print(
    "Predicted Species:",
    predicted_species
)


# ============================================================
# 32. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("PROJECT COMPLETED SUCCESSFULLY!")

print("=" * 70)

print("""
Project Summary:

1. Iris dataset loaded from scikit-learn.
2. Dataset shape, data types and missing values checked.
3. Descriptive statistics calculated.
4. Species distribution visualized.
5. Pairplot created.
6. Box plots created.
7. Correlation heatmap created.
8. Feature selection discussed.
9. Dataset split into training and testing sets.
10. Logistic Regression trained.
11. KNN trained.
12. Decision Tree trained.
13. Accuracy calculated for all models.
14. Classification reports generated.
15. Confusion matrices generated.
16. Model accuracy comparison created.
17. Best-performing model identified.
18. Feature importance analyzed.
19. Sample flower prediction performed.

All graphs have been saved inside the 'plots' folder.
""")

print("\nBest Model:", best_model_name)

print(
    "Best Accuracy:",
    f"{best_accuracy:.2f}%"
)

print("\nThank you!")