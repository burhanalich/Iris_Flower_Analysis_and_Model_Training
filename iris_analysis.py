# ============================================================
#   Iris Flower Analysis & Model Training
#   KFUEIT - BS-AINT | SVC Classifier
# ============================================================

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
df = pd.read_csv(r"D:\Projects\Ai Projects\Iris_Flower_Analysis_and_Model_Training\iris_project\IRIS.csv")

print("=" * 50)
print("DATASET PREVIEW")
print("=" * 50)
print(df.head())

print("\nDATASET INFO:")
df.info()

print("\nDATASET STATISTICS:")
print(df.describe())

# ─────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────

# --- Pairplot ---
sns.pairplot(df, hue='species')
plt.suptitle("Pairplot - Iris Dataset", y=1.02)
plt.savefig("pairplot.png", dpi=100, bbox_inches='tight')
plt.show()
print("Pairplot saved as pairplot.png")

# --- Box Plots ---
def boxPlot(y):
    sns.boxplot(x="species", y=y, data=df)

plt.figure(figsize=(10, 10))
for i, column in enumerate(df.columns[:-1]):
    plt.subplot(2, 2, i + 1)
    boxPlot(column)
    plt.title(f'{column} distribution by species')
plt.tight_layout()
plt.savefig("boxplots.png", dpi=100, bbox_inches='tight')
plt.show()
print("Box plots saved as boxplots.png")

# --- Violin Plots ---
def violinPlot(y):
    sns.violinplot(data=df, x='species', y=y, inner="box")

plt.figure(figsize=(14, 10))
for i, column in enumerate(df.columns[:-1]):
    plt.subplot(2, 2, i + 1)
    violinPlot(column)
    plt.title(f'{column} distribution by species')
plt.tight_layout()
plt.savefig("violinplots.png", dpi=100, bbox_inches='tight')
plt.show()
print("Violin plots saved as violinplots.png")

# ─────────────────────────────────────────
# 3. DATA PREPROCESSING
# ─────────────────────────────────────────
X = df.drop(['species'], axis=1)   # Features
y = df['species']                  # Target

# Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=10
)

# StandardScaler
cols = X_train.columns
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train = pd.DataFrame(X_train_scaled, columns=cols)
X_test  = pd.DataFrame(X_test_scaled,  columns=cols)

print("\nScaled Training Data (first 5 rows):")
print(X_train.head())

# ─────────────────────────────────────────
# 4. MODEL TRAINING - SVC
# ─────────────────────────────────────────
svc = SVC()
svc.fit(X_train, y_train)

# ─────────────────────────────────────────
# 5. MODEL EVALUATION
# ─────────────────────────────────────────
y_pred       = svc.predict(X_test)
y_pred_train = svc.predict(X_train)

print("\n" + "=" * 50)
print("MODEL RESULTS")
print("=" * 50)
print(f"Training Accuracy : {accuracy_score(y_train, y_pred_train):.4f}")
print(f"Testing  Accuracy : {accuracy_score(y_test,  y_pred):.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=svc.classes_)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - SVC")
plt.savefig("confusion_matrix.png", dpi=100, bbox_inches='tight')
plt.show()
print("Confusion matrix saved as confusion_matrix.png")
