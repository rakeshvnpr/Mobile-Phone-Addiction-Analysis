# Mobile Phone Addiction Prediction - training script
# Run: python train_model.py
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

HERE = Path(__file__).parent
FEATURES = ["Age", "Gender", "Daily_Screen_Time", "Social_Media_Hours", "Gaming_Hours",
            "Sleep_Hours", "Study_Hours", "Phone_Pickups", "Anxiety_Level", "Academic_Performance"]
TARGET = "Addicted"   # 1 = Addicted, 0 = Not Addicted

def make_synthetic(n=3000, seed=42):
    """DEMO data only. The target comes from a formula we chose, plus random noise."""
    r = np.random.default_rng(seed)
    screen = r.uniform(1, 14, n).round(1)
    social = (screen * r.uniform(0.1, 0.6, n)).round(1)
    gaming = (screen * r.uniform(0.0, 0.35, n)).round(1)
    sleep = np.clip(9 - 0.25 * screen + r.normal(0, 1, n), 3, 11).round(1)
    study = np.clip(r.normal(5 - 0.2 * screen, 1.2, n), 0, 10).round(1)
    pickups = np.clip(r.normal(30 + 12 * screen, 25, n), 5, 300).round()
    anxiety = np.clip(r.normal(3 + 0.35 * screen, 1.8, n), 1, 10).round()
    academic = np.clip(r.normal(82 - 1.8 * screen, 9, n), 35, 100).round()
    z = (0.35*screen + 0.3*social + 0.2*gaming - 0.55*sleep - 0.15*study
         + 0.008*pickups + 0.25*anxiety - 0.02*academic)
    y = (z + r.logistic(0, 0.7, n) > np.quantile(z, 0.70)).astype(int)
    df = pd.DataFrame(dict(zip(FEATURES, [r.integers(15, 36, n), r.choice(["Female", "Male"], n),
         screen, social, gaming, sleep, study, pickups, anxiety, academic])))
    df[TARGET] = y
    for col in ["Sleep_Hours", "Study_Hours", "Anxiety_Level"]:   # some missing values
        df.loc[r.choice(n, n // 50, replace=False), col] = np.nan
    return df

# 1. Load data (put your real file here as dataset.csv with the same column names)
real = HERE / "dataset.csv"
df = pd.read_csv(real) if real.exists() else make_synthetic()
source = "dataset.csv" if real.exists() else "SYNTHETIC demo data"
df = df[FEATURES + [TARGET]].drop_duplicates().dropna(subset=[TARGET, "Gender"])
print("Data:", source, df.shape, "\n", df[TARGET].value_counts())

# 2. Split 70/30 (as in the review slides), then preprocess using TRAIN data only
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df[TARGET].astype(int), test_size=0.30, stratify=df[TARGET], random_state=42)
X_train, X_test = X_train.copy(), X_test.copy()
medians = X_train.median(numeric_only=True)
X_train, X_test = X_train.fillna(medians), X_test.fillna(medians)
encoder = LabelEncoder()
X_train["Gender"] = encoder.fit_transform(X_train["Gender"])
X_test["Gender"] = encoder.transform(X_test["Gender"])
scaler = StandardScaler()
A, B = scaler.fit_transform(X_train), scaler.transform(X_test)

# 3. Train. class_weight="balanced" handles class imbalance
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8,
                                            class_weight="balanced", random_state=42),
    "AdaBoost": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, class_weight="balanced"),
                                   n_estimators=150, random_state=42),
}
rows, details = [], {}
for name, m in models.items():
    cv = cross_validate(m, A, y_train, cv=5, scoring=["f1", "recall"])   # used to pick the best
    m.fit(A, y_train)
    pred, prob = m.predict(B), m.predict_proba(B)[:, 1]
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred), "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, prob),
                 "CV F1": cv["test_f1"].mean(), "CV Recall": cv["test_recall"].mean()})
    fpr, tpr, _ = roc_curve(y_test, prob)
    details[name] = {"cm": confusion_matrix(y_test, pred), "fpr": fpr, "tpr": tpr,
                     "report": classification_report(y_test, pred,
                                                     target_names=["Not Addicted", "Addicted"])}
    print(f"\n{name}\n{details[name]['report']}Confusion matrix:\n{details[name]['cm']}")

# 4. Compare and save. Rule: among models within 0.01 of the top cross-validated F1,
#    take the highest cross-validated Recall (test set is not used to choose)
table = pd.DataFrame(rows).sort_values("CV F1", ascending=False)
close = table[table["CV F1"] >= table["CV F1"].max() - 0.01]
best = close.sort_values("CV Recall", ascending=False).iloc[0]["Model"]
table = table.round(3)
imp = permutation_importance(models[best], B, y_test, scoring="f1", n_repeats=10, random_state=42)
print("\n", table.to_string(index=False), "\n\nBest model:", best)

joblib.dump(models[best], HERE / "phone_addiction_model.pkl")
joblib.dump(scaler, HERE / "scaler.pkl")
joblib.dump(encoder, HERE / "encoder.pkl")
joblib.dump(FEATURES, HERE / "columns.pkl")
joblib.dump({"table": table, "details": details, "best": best, "source": source,
             "importance": pd.Series(imp.importances_mean, index=FEATURES).sort_values()},
            HERE / "results.pkl")
df.to_csv(HERE / "data_used.csv", index=False)
