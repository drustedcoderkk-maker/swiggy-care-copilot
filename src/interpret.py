import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from train import load_data, split

X, y = load_data()
X_train, X_test, y_train, y_test = split(X, y)
X_train, X_test = X_train.astype(float), X_test.astype(float)

scaler = StandardScaler().fit(X_train)
Xtr = scaler.transform(X_train)

# L2 vs L1 at the same strength (C=0.1). L1 needs liblinear; lbfgs would raise an error.
l2 = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
l1 = LogisticRegression(C=0.1, l1_ratio=1, solver="liblinear", random_state=42)
l2.fit(Xtr, y_train)
l1.fit(Xtr, y_train)
print("L2 zero coefficients:", int((l2.coef_ == 0).sum()))
print("L1 zero coefficients:", int((l1.coef_ == 0).sum()))   
print("L1 removes:", list(X_train.columns[l1.coef_[0] == 0]))         

# Random forest: OOB score, impurity importance, permutation importance
rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20,
                            oob_score=True, random_state=42).fit(X_train, y_train)
print("OOB score:", rf.oob_score_)
imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(10)
perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42)
perm_s = pd.Series(perm.importances_mean, index=X_train.columns)
table = pd.DataFrame({"impurity_importance": imp, "permutation_importance": perm_s[imp.index]})
print(table.round(4).to_markdown())