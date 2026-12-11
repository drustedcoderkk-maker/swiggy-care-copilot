import os

import pandas as pd


def read_orders(path):
    """Load the orders CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


def read_tickets(path):
    """Load the tickets CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


def audit_orders(df):
    """Return a dict with shape, dtypes, missing counts, duplicates, and describe()."""
    shape = df.shape
    dtypes = df.dtypes
    missing_counts = df.isna().sum()
    duplicate_row_count = int(df.duplicated().sum())
    numeric_describe = df.describe()

    audit = {
        "shape": shape,
        "dtypes": dtypes,
        "missing_counts": missing_counts,
        "duplicate_row_count": duplicate_row_count,
        "numeric_describe": numeric_describe,
    }
    return audit


def clean_orders(df):
    """
    Clean orders:
    - drop exact duplicate rows (keep first)
    - parse order_date with format %d-%m-%Y
    - fill missing restaurant_rating and customer_age with median
    - add is_high_value_order for upper IQR outliers of order_value_inr
    """
    cleaned = df.copy()

    # Exact duplicate rows: keep the first occurrence
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)

    # Dates are stored as day-month-year strings in the raw file
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"], format="%d-%m-%Y"
    )

    # Median is robust when a few extreme values exist
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    # IQR fence for high-value orders (upper outliers only)
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = cleaned["order_value_inr"] > upper_fence

    # Store fill values used so the main block can report them
    cleaned.attrs["rating_fill_value"] = float(rating_median)
    cleaned.attrs["age_fill_value"] = float(age_median)
    cleaned.attrs["high_value_upper_fence"] = float(upper_fence)

    return cleaned


if __name__ == "__main__":
    audit = audit_orders(read_orders("data/raw/orders.csv"))
    with open("docs/data_audit.md", "w", encoding="utf-8") as f:
        f.write("# Data audit\n\n")
        f.write(f"Shape: {audit['shape']}\n\n")
        f.write(f"Duplicated rows: {audit['duplicate_row_count']}\n\n")
        f.write("## Data types\n\n" + audit["dtypes"].astype(str).to_markdown() + "\n\n")
        f.write("## Missing values\n\n" + audit["missing_counts"].to_markdown() + "\n\n")
        f.write("## Numeric summary\n\n" + audit["numeric_describe"].to_markdown() + "\n")
        f.write("\n## Cleaning choices\n\n")
        f.write("- Duplicates: exact copies removed, keeping the first, because : A repeated order counts twice in every average and model fit. Copies could also land in both train and test, which inflates the scores.\n")
        f.write("- Dates: order_date parsed with %d-%m-%Y because : It arrives as text. Stating the format stops 03-04-2026 being read as 4 March instead of 3 April, and helps derive month, weekday and weekend features.\n")
        f.write("- restaurant_rating: filled with the median because : The median is a robust measure of central tendency that is less affected by extreme values than the mean.\n")
        f.write("- customer_age: filled with the median because : The median is a robust measure of central tendency that is less affected by extreme values than the mean.\n")
        f.write("- High-value orders: flagged, not deleted, because : These orders are important for business analysis and should not be removed from the dataset.\n")
        f.write("\n## Feature choices\n\n")
        f.write("- Distance band edges (km): 0, 2, 5, 10, 15; each band includes its lower edge.\n")
        f.write("- Membership is mapped Basic=0, Silver=1, Gold=2. Alphabetical codes would give Gold=1 and Silver=2, ranking Silver above Gold. The explicit mapping keeps the real order.\n")
        f.write("- Features are not scaled here; the scaler is fitted in Part B on training data only, so that test rows do not influence it and the test score stays honest.\n")
        f.write("- Known simplification: cleaning and segmentation statistics use all rows.\n")


    clean = clean_orders(read_orders("data/raw/orders.csv"))
    assert len(clean) == 4000
    assert clean.isna().sum().sum() == 0
    assert clean["order_id"].is_unique
    os.makedirs("data/processed", exist_ok=True)
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    print("High-value orders:", clean["is_high_value_order"].sum())


        
