import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def customer_table(orders):
    """One row per customer with the three segmentation columns."""
    return orders.drop_duplicates(subset="customer_id")[["customer_id"] + COLS].reset_index(drop=True)  # keep customer_id and COLS, remove repeated customers


def evaluate_k(X):
    """Inertia and silhouette score for K = 2 to 6."""
    rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": model.inertia_, "silhouette": silhouette_score(X, model.labels_)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    orders = pd.read_csv("data/processed/orders_features.csv")
    customers = customer_table(orders)
    assert len(customers) == 1048

    scaler = StandardScaler()
    X = scaler.fit_transform(customers[COLS])
    k_table = evaluate_k(X)
    print(k_table)

    K = 3
    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10).fit(X)
    customers["segment"] = kmeans.labels_

    # Join the segment onto every order, using customer_id
    orders_model = orders.merge(customers[["customer_id", "segment"]], on="customer_id")
    assert len(orders_model) == 4000

    # Profile: per segment, customers, mean of the 3 columns, order-level refund rate
    profile = customers.groupby("segment")[COLS].mean()
    profile.insert(0, "customer_count", customers.groupby("segment").size())
    refund = orders_model.groupby("segment")["refund_requested"].mean().mul(100)
    profile["refund_rate_pct"] = refund
    print(profile)

    orders_model.to_csv("data/processed/orders_model.csv", index=False)
    customers[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans}, "models/segmenter.pkl")