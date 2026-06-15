# Iris Flower Analysis & Model Training
**KFUEIT | BS-AINT | SVC Classifier**

---

## Setup in VS Code

### Step 1 — Install Python libraries
Open the terminal in VS Code and run:
```
pip install -r requirements.txt
```

### Step 2 — Download the Dataset
Download `IRIS.csv` from Kaggle:
👉 https://www.kaggle.com/datasets/arshid/iris-flower-dataset

Put `IRIS.csv` in the **same folder** as `iris_analysis.py`

### Step 3 — Run the project
```
python iris_analysis.py
```

---

## Project Structure
```
iris_project/
│
├── iris_analysis.py      ← Main code (run this)
├── IRIS.csv              ← Dataset (download from Kaggle)
├── requirements.txt      ← Python libraries
├── README.md             ← This file
│
└── Output files (auto-generated when you run):
    ├── pairplot.png
    ├── boxplots.png
    ├── violinplots.png
    └── confusion_matrix.png
```

---

## What the Code Does

| Step | Description |
|------|-------------|
| Load Data | Reads IRIS.csv into a DataFrame |
| EDA | Pairplot, Box plots, Violin plots |
| Preprocessing | Train-test split (80/20), StandardScaler |
| Model | SVC (Support Vector Classifier) |
| Evaluation | Training & Testing accuracy + Confusion Matrix |

---

## Expected Output
- Training Accuracy: ~0.9833
- Testing Accuracy: ~0.9667 (may vary slightly)
