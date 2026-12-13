import joblib
import pandas as pd

from data import clean_orders
from features import build_features

RISK_THRESHOLD = 0.2
SEGMENTS = pd.read_csv("data/processed/customer_segments.csv").set_index("customer_id")["segment"]
COLUMNS = joblib.load("models/feature_columns.pkl")
DROP = ["order_id", "customer_id", "order_date", "city", "membership_level",
        "distance_band", "refund_requested", "segment"]


def load_model(version):
    return joblib.load(f"models/model_{version}.pkl")


def _prepare(df):
    feats = build_features(df)
    feats["segment"] = feats["customer_id"].map(SEGMENTS)
    feats = pd.get_dummies(feats, columns=["segment"], prefix="segment", dtype=int)
    feats = feats.drop(columns=[c for c in DROP if c in feats.columns])
    return feats.reindex(columns=COLUMNS, fill_value=0).astype(float)


_clean = pd.read_csv("data/processed/orders_clean.csv")
_q1, _q3 = _clean["order_value_inr"].quantile([0.25, 0.75])
HIGH_VALUE_FENCE = _q3 + 1.5 * (_q3 - _q1)   # same rule as clean_orders, fixed from all 4,000 orders


def predict_one(order_dict, version="v2"):
    df = pd.DataFrame([order_dict])
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")
    df["is_high_value_order"] = df["order_value_inr"] > HIGH_VALUE_FENCE
    p = load_model(version).predict_proba(_prepare(df))[:, 1][0]
    return float(p)

def predict_batch(input_csv, output_csv, version="v2"):
    df = pd.read_csv(input_csv)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["is_high_value_order"] = df["order_value_inr"] > HIGH_VALUE_FENCE
    proba = load_model(version).predict_proba(_prepare(df))[:, 1]
    out = pd.DataFrame({
        "order_id": df["order_id"],
        "risk_probability": proba,
        "risk_flag": proba >= RISK_THRESHOLD,     
    })
    out.to_csv(output_csv, index=False)
    return out