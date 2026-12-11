import pandas as pd

from data import clean_orders, read_orders

COLS = ["order_value_inr", "delivery_distance_km",
        "actual_delivery_min", "restaurant_rating"]


def five_number(df):
    """(a) min, Q1, median, Q3, max for each column in COLS."""
    return df[COLS].describe(percentiles=[0.25, 0.5, 0.75]).loc[['min', '25%', '50%', '75%', 'max']]


def outlier_counts(df):
    """(b) Number of values outside either IQR fence, per column."""
    counts = {}
    for col in COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        counts[col] = df[(df[col] < low) | (df[col] > high)].shape[0]
    return pd.Series(counts, name="outliers")


def correlations(df):
    """(c) Correlation with refund_requested, largest absolute value first."""
    numeric = df.select_dtypes(include="number")
    corr = numeric.corrwith(df["refund_requested"])  # correlate every column with refund_requested, then drop itself
    return corr.drop("refund_requested").sort_values(key=abs, ascending=False).rename("correlation")


def refund_rate(df, column):
    """(d) Percent of orders refunded, per group."""
    return df.groupby(column)["refund_requested"].mean().mul(100).rename("refund_rate").sort_values(ascending=False)


if __name__ == "__main__":
    df = clean_orders(read_orders("data/raw/orders.csv"))
    with open("docs/eda_findings.md", "w", encoding="utf-8") as f:
        f.write("# EDA findings\n\nComputed on the 4,000 cleaned orders.\n\n")
        f.write("## Five-number summary\n\n" + five_number(df).to_markdown() + "\n\n")
        f.write("Skewness:\n\n" + df[COLS].skew().to_markdown() + "\n\n")
        f.write("## Outliers (1.5 x IQR)\n\n" + outlier_counts(df).to_markdown() + "\n\n")
        f.write("## Correlation with refund_requested\n\n" + correlations(df).to_markdown() + "\n\n")
        for col in ["city_tier", "payment_mode", "weather"]:
            f.write(f"## Refund rate (%) by {col}\n\n" + refund_rate(df, col).to_markdown() + "\n\n")

        f.write("## Takeaways\n\n")
        f.write("- Most skewed column: order_value_inr (skew 12.59), because : The distribution is highly right-skewed, indicating a few very high-value orders.\n")
        f.write("- Strongest link with refunds: actual_delivery_min (0.33), which suggests : Orders with longer delivery times are more likely to be refunded.\n")
        f.write("- Largest refund-rate gap: weather, Rain 14.7% vs Clear 9.7%, probably because : Adverse weather conditions may lead to delivery delays and increased customer dissatisfaction. \n")