from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 6)
np.random.seed(42)


DATA_PATH = Path("archive/titanic.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Missing archive/titanic.csv. The renamed Kaggle file should be stored in the archive folder."
    )

print("Loading data from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)
print("Loaded shape:", df.shape)
print(df.head().to_string(index=False))

print("\nProblem type: classification")
print("Target column: Survived")

print("\nInspecting data")
print("Duplicate rows:", df.duplicated().sum())
print("Missing values (%):")
print((df.isna().mean() * 100).sort_values(ascending=False).round(2).to_string())

df = df.drop_duplicates().copy()

# Simple Matplotlib visual for the target distribution
target_counts = df["Survived"].value_counts().sort_index()
plt.figure(figsize=(7, 5))
plt.bar(["Did not survive", "Survived"], target_counts.values, color=["#d95f02", "#1b9e77"])
plt.title("Titanic Survival Counts")
plt.xlabel("Outcome")
plt.ylabel("Number of passengers")
for index, value in enumerate(target_counts.values):
    plt.text(index, value + 2, str(value), ha="center", va="bottom", fontsize=10)
plt.tight_layout()
target_plot_path = OUTPUT_DIR / "target_distribution_matplotlib.png"
plt.savefig(target_plot_path, dpi=160, bbox_inches="tight")
plt.show()
plt.close()
print("Saved Matplotlib target plot to:", target_plot_path)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.countplot(data=df, x="Survived", ax=axes[0, 0], palette="Set2")
axes[0, 0].set_title("Target Distribution")
axes[0, 0].set_xlabel("Survived")
axes[0, 0].set_ylabel("Count")

sns.countplot(data=df, x="Sex", hue="Survived", ax=axes[0, 1], palette="Set1")
axes[0, 1].set_title("Survival by Sex")
axes[0, 1].set_xlabel("Sex")
axes[0, 1].set_ylabel("Count")

sns.histplot(data=df, x="Age", hue="Survived", bins=30, kde=True, ax=axes[1, 0])
axes[1, 0].set_title("Age Distribution by Survival")

sns.histplot(data=df, x="Fare", hue="Survived", bins=30, kde=True, ax=axes[1, 1])
axes[1, 1].set_title("Fare Distribution by Survival")
axes[1, 1].set_xlim(0, df["Fare"].quantile(0.99))

plt.tight_layout()
eda_path = OUTPUT_DIR / "eda_overview.png"
plt.savefig(eda_path, dpi=160, bbox_inches="tight")
plt.show()
plt.close()
print("Saved EDA plot to:", eda_path)

target_column = "Survived"
feature_columns = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
model_df = df[feature_columns + [target_column]].copy()
X = model_df.drop(columns=[target_column])
y = model_df[target_column].astype(int)

numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

print("\nFeature matrix shape:", X.shape)
print("Target balance:")
print(y.value_counts(normalize=True).rename("proportion").round(4).to_string())

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full,
)

print("\nSplit sizes")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

try:
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
except TypeError:
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False)),
        ]
    )

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

X_train_ready = preprocessor.fit_transform(X_train)
X_val_ready = preprocessor.transform(X_val)
X_test_ready = preprocessor.transform(X_test)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    alpha=0.001,
    learning_rate_init=0.001,
    random_state=42,
    shuffle=True,
)

classes = np.array([0, 1])
epochs = 40
history = {"loss": [], "train_accuracy": [], "val_accuracy": []}

print("\nTraining model")
for epoch in range(epochs):
    if epoch == 0:
        mlp_model.partial_fit(X_train_ready, y_train, classes=classes)
    else:
        mlp_model.partial_fit(X_train_ready, y_train)

    train_accuracy = accuracy_score(y_train, mlp_model.predict(X_train_ready))
    val_accuracy = accuracy_score(y_val, mlp_model.predict(X_val_ready))
    history["loss"].append(mlp_model.loss_)
    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(
            f"Epoch {epoch + 1:02d}/{epochs} - loss: {mlp_model.loss_:.4f} - "
            f"train_acc: {train_accuracy:.4f} - val_acc: {val_accuracy:.4f}"
        )

history_df = pd.DataFrame(history)
print("\nTraining history tail:")
print(history_df.tail().round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history["loss"], color="tab:blue")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")

axes[1].plot(history["train_accuracy"], label="Train Accuracy", color="tab:green")
axes[1].plot(history["val_accuracy"], label="Validation Accuracy", color="tab:orange")
axes[1].set_title("Accuracy Over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

plt.tight_layout()
training_path = OUTPUT_DIR / "training_curves.png"
plt.savefig(training_path, dpi=160, bbox_inches="tight")
plt.show()
plt.close()
print("Saved training plot to:", training_path)

y_test_pred = mlp_model.predict(X_test_ready)
y_test_prob = mlp_model.predict_proba(X_test_ready)[:, 1]

print("\nTest metrics")
print("Accuracy:", round(accuracy_score(y_test, y_test_pred), 4))
print("Precision:", round(precision_score(y_test, y_test_pred), 4))
print("Recall:", round(recall_score(y_test, y_test_pred), 4))
print("F1-score:", round(f1_score(y_test, y_test_pred), 4))
print("\nClassification report:\n")
print(classification_report(y_test, y_test_pred))

cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
cm_path = OUTPUT_DIR / "confusion_matrix.png"
plt.savefig(cm_path, dpi=160, bbox_inches="tight")
plt.show()
plt.close()
print("Saved confusion matrix to:", cm_path)

sample_features = X_test.head(8).copy()
sample_predictions = mlp_model.predict(X_test_ready[:8])
sample_probabilities = mlp_model.predict_proba(X_test_ready[:8])[:, 1]

sample_results = sample_features.copy()
sample_results["predicted_survival"] = sample_predictions
sample_results["survival_probability"] = np.round(sample_probabilities, 3)

print("\nSample predictions:")
print(sample_results.to_string(index=False))

    