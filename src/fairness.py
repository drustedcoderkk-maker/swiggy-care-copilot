import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from train import load_data, split

RISK_THRESHOLD = 0.2
X, y = load_data()
X_train, X_test, y_train, y_test = split(X, y)
X_test = X_test.astype(float)

model = joblib.load("models/model_v2.pkl")
flag = (model.predict_proba(X_test)[:, 1] >= RISK_THRESHOLD).astype(int)

rows = []
for name, col in [("Metro", "city_tier_Metro"), ("Tier-2", "city_tier_Tier-2")]:
    mask = X_test[col] == 1
    rows.append({
        "group": name,
        "n_orders": int(mask.sum()),
        "positives": y_test[mask].sum(),                                  
        "pct_flagged": flag[mask].mean() * 100,                               
        "recall": recall_score(y_test[mask], flag[mask]),
        "precision": precision_score(y_test[mask], flag[mask], zero_division=0),
    })
table = pd.DataFrame(rows)
print(table.round(3).to_markdown(index=False))
print("Gaps (abs):",
      "flagged", abs(table.pct_flagged[0] - table.pct_flagged[1]),
      "recall", abs(table.recall[0] - table.recall[1]),
      "precision", abs(table.precision[0] - table.precision[1]))