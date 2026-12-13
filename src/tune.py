import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from train import load_data, split


import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_data()
X_train, X_test, y_train, y_test = split(X, y)
X_train, X_test = X_train.astype(float), X_test.astype(float)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf_grid = {"max_depth": [3, 5, 8], "min_samples_leaf": [5, 10, 20], "n_estimators": [200, 400]}
xgb_dist = {"max_depth": [2, 3, 4, 6], "learning_rate": [0.01, 0.03, 0.1],
            "n_estimators": [100, 200, 400], "subsample": [0.6, 0.8, 1.0]}

rf_search = GridSearchCV(RandomForestClassifier(oob_score=True, random_state=42),
                         rf_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
xgb_search = RandomizedSearchCV(XGBClassifier(random_state=42, eval_metric="logloss"),
                                xgb_dist, n_iter=15, scoring="roc_auc", cv=cv,
                                random_state=42, n_jobs=-1)

for name, s in [("random_forest", rf_search), ("xgboost", xgb_search)]:
    s.fit(X_train, y_train)
    best = s.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    print(name)
    print("  combinations evaluated:", len(s.cv_results_["params"]))   
    print("  best_params_:", s.best_params_)             
    print("  CV AUC:", s.best_score_)                    
    print("  test precision", precision_score(y_test, pred),
          "recall", recall_score(y_test, pred),
          "F1", f1_score(y_test, pred), "AUC", roc_auc_score(y_test, proba))



champ = xgb_search.best_estimator_      # chosen by CV score
proba = champ.predict_proba(X_test)[:, 1]
rows = []
for t in [0.2, 0.3, 0.4, 0.5]:
    pred = (proba >= t).astype(int)
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "precision": precision_score(y_test, pred, zero_division=0),
                 "recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "cost_INR": 15 * fp + 120 * fn})  
cost_table = pd.DataFrame(rows)
print(cost_table.round(3).to_markdown(index=False))
print("Cheapest threshold:", cost_table.loc[cost_table.cost_INR.idxmin(), "threshold"])



baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
baseline.fit(X_train, y_train)
joblib.dump(baseline, "models/model_v1.pkl")
joblib.dump(champ, "models/model_v2.pkl")
joblib.dump(list(X_train.columns), "models/feature_columns.pkl")
print("v1 AUC", roc_auc_score(y_test, baseline.predict_proba(X_test)[:, 1]),
      "v2 AUC", roc_auc_score(y_test, proba))