import pandas as pd


def build_features(df):
    """Add model features to a cleaned orders table."""
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])

    # Date features
    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.day_of_week          # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)    # Saturday/Sunday

    # Derived features
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # Distance bands (km); each band includes its lower edge
    out["distance_band"] = pd.cut(out["delivery_distance_km"],
                                  bins=[0, 2, 5, 10, 15],
                                  labels=["0-2", "2-5", "5-10", "10-15"],
                                  right=False)

    # Basic < Silver < Gold
    out["membership_level_code"] = out["membership_level"].map({"Basic": 0, "Silver": 1, "Gold": 2})

    # One-hot columns for the four nominal columns
    out = pd.get_dummies(
        out,
        columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
        dtype=int,
    )
    return out


if __name__ == "__main__":
    clean = pd.read_csv("data/processed/orders_clean.csv")
    feats = build_features(clean)
    assert feats["distance_band"].notna().all()
    assert feats["membership_level_code"].notna().all()
    feats.to_csv("data/processed/orders_features.csv", index=False)
    print(feats.shape)