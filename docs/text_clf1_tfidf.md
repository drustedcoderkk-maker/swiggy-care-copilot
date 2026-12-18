## Classifier 1: TF-IDF + logistic regression

Vectoriser fitted on the 720 training tickets only; test set = 180 tickets (30 per class).

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |       0.903 |    0.933 |      0.918 |        30 |
| food_quality          |       1     |    0.933 |      0.966 |        30 |
| late_delivery         |       0.935 |    0.967 |      0.951 |        30 |
| payment_failure       |       0.938 |    1     |      0.968 |        30 |
| refund_status         |       1     |    0.9   |      0.947 |        30 |
| wrong_or_missing_item |       0.935 |    0.967 |      0.951 |        30 |
| macro avg             |       0.952 |    0.95  |      0.95  |       180 |

### Confusion matrix (rows = true, columns = predicted)

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             28 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |
