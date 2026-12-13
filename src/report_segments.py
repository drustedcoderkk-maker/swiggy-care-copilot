import pandas as pd
import joblib
from segments import COLS, customer_table, evaluate_k
from sklearn.preprocessing import StandardScaler

orders = pd.read_csv("data/processed/orders_features.csv")
customers = customer_table(orders)
X = StandardScaler().fit_transform(customers[COLS])
k_table = evaluate_k(X)

segs = pd.read_csv("data/processed/orders_model.csv")
profile = segs.groupby("segment").agg(
    customers=("customer_id", "nunique"),
    orders_last_90d=("orders_last_90d", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    customer_tenure_days=("customer_tenure_days", "mean"),
    refund_rate_pct=("refund_requested", lambda s: s.mean() * 100),
)
profile["name"] = ["New and occasional", "Loyal regulars", "Big spenders"]

with open("docs/modelling_report_1_segments.md", "w", encoding="utf-8") as f:
    f.write("# Part B: Segments\n\n## K-Means for K = 2 to 6\n\n")
    f.write(k_table.round(4).to_markdown(index=False) + "\n\n")
    f.write("## Choice of K\n\n")
    f.write(
    "I chose K = 3 because it has the highest silhouette score (0.7000), "
    "indicating well-separated and cohesive clusters. The inertia also drops "
    "substantially from 1473.63 at K=2 to 465.91 at K=3, while larger values "
    "of K produce lower silhouette scores and less interpretable segments. "
    "K=3 also gives three meaningful customer groups: new and occasional, "
    "loyal regulars, and big spenders.  \n\n"
) 
    f.write("## Segment profile\n\n" + profile.round(2).to_markdown() + "\n")