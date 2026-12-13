# Part B: Segments

## K-Means for K = 2 to 6

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |  1473.63  |       0.5337 |
|   3 |   465.906 |       0.7    |
|   4 |   362.448 |       0.5825 |
|   5 |   305.302 |       0.577  |
|   6 |   260.357 |       0.4918 |

## Choice of K

I chose K = 3 because it has the highest silhouette score (0.7000), indicating well-separated and cohesive clusters. The inertia also drops substantially from 1473.63 at K=2 to 465.91 at K=3, while larger values of K produce lower silhouette scores and less interpretable segments. K=3 also gives three meaningful customer groups: new and occasional, loyal regulars, and big spenders.  

## Segment profile

|   segment |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate_pct | name               |
|----------:|------------:|------------------:|----------------------:|-----------------------:|------------------:|:-------------------|
|         0 |         366 |              2.34 |                326.4  |                  61.71 |             11.41 | New and occasional |
|         1 |         412 |             14.66 |                278.55 |                 701.58 |              9.9  | Loyal regulars     |
|         2 |         270 |              5.37 |                743.8  |                 499.36 |             12.78 | Big spenders       |
