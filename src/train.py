import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

DROP = ["order_id", "customer_id", "order_date", "city", "membership_level",
        "distance_band", "refund_requested"]

def metrics(name, model, Xte, y_test):
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    return {"model": name,
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "AUC": roc_auc_score(y_test, proba)}


def load_data():
    df = pd.read_csv("data/processed/orders_model.csv")
    df = pd.get_dummies(df, columns=["segment"], prefix="segment", dtype=int)
    y = df["refund_requested"]
    X = df.drop(columns=DROP)
    X = pd.get_dummies(X, columns=["distance_band"], dtype=int) if "distance_band" in X else X
    return X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    print(y_train.value_counts(), y_test.value_counts())
    print("Always-no-refund accuracy:", 1 - y_test.mean())  

    scaler = StandardScaler().fit(X_train)  
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr, y_train)
    pred = lr.predict(Xte)
    proba = lr.predict_proba(Xte)[:, 1]
    print(confusion_matrix(y_test, pred))
    print("precision", precision_score(y_test, pred), "recall", recall_score(y_test, pred),
          "F1", f1_score(y_test, pred), "AUC", roc_auc_score(y_test, proba))

    X_train = X_train.astype(float)
    X_test = X_test.astype(float)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "random_forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42),
        "xgboost": XGBClassifier(n_estimators=200, random_state=42, eval_metric="logloss"),
    }
    rows = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        cv_auc = cross_val_score(m, X_train, y_train, cv=cv, scoring="roc_auc")
        row = metrics(name, m, X_test, y_test)
        row["train_AUC"] = roc_auc_score(y_train, m.predict_proba(X_train)[:, 1])
        row["cv_AUC_mean"] = cv_auc.mean()
        row["cv_AUC_std"] = cv_auc.std()
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_markdown(index=False))