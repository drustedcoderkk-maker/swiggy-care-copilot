# EDA findings

Computed on the 4,000 cleaned orders.

## Five-number summary

|     |   order_value_inr |   delivery_distance_km |   actual_delivery_min |   restaurant_rating |
|:----|------------------:|-----------------------:|----------------------:|--------------------:|
| min |                95 |                    0.4 |                    13 |                 2.5 |
| 25% |               245 |                    2.4 |                    39 |                 3.8 |
| 50% |               311 |                    3.7 |                    49 |                 4.1 |
| 75% |               429 |                    5.4 |                    59 |                 4.4 |
| max |              8874 |                   14   |                   290 |                 5   |

Skewness:

|                      |         0 |
|:---------------------|----------:|
| order_value_inr      | 12.5939   |
| delivery_distance_km |  1.06488  |
| actual_delivery_min  |  2.59917  |
| restaurant_rating    | -0.143823 |

## Outliers (1.5 x IQR)

|                      |   outliers |
|:---------------------|-----------:|
| order_value_inr      |        410 |
| delivery_distance_km |        105 |
| actual_delivery_min  |        105 |
| restaurant_rating    |         23 |

## Correlation with refund_requested

|                      |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |    0.332252   |
| restaurant_rating    |   -0.11998    |
| order_hour           |    0.0783685  |
| items_count          |    0.0503297  |
| avg_order_value_inr  |    0.0366162  |
| orders_last_90d      |   -0.0364091  |
| customer_tenure_days |   -0.0175184  |
| delivery_distance_km |    0.0160576  |
| promised_eta_min     |    0.0143241  |
| customer_age         |   -0.00721043 |
| order_value_inr      |    0.0031691  |

## Refund rate (%) by city_tier

| city_tier   |   refund_rate |
|:------------|--------------:|
| Tier-2      |       13.0967 |
| Metro       |       10.0534 |

## Refund rate (%) by payment_mode

| payment_mode     |   refund_rate |
|:-----------------|--------------:|
| Cash on Delivery |       12.1037 |
| Wallet           |       11.33   |
| Card             |       10.7672 |
| UPI              |       10.0603 |

## Refund rate (%) by weather

| weather   |   refund_rate |
|:----------|--------------:|
| Rain      |      14.6753  |
| Clear     |       9.72136 |

## Takeaways

- Most skewed column: order_value_inr (skew 12.59), because : The distribution is highly right-skewed, indicating a few very high-value orders.
- Strongest link with refunds: actual_delivery_min (0.33), which suggests : Orders with longer delivery times are more likely to be refunded.
- Largest refund-rate gap: weather, Rain 14.7% vs Clear 9.7%, probably because : Adverse weather conditions may lead to delivery delays and increased customer dissatisfaction. 
