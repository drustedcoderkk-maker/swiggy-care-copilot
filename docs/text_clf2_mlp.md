## Classifier 2: sentence embeddings + PyTorch network

Architecture: Linear(384, 64), ReLU, Dropout(0.3), Linear(64, 6). Adam, learning rate 0.001, weight decay 1e-4, 150 epochs, full batch.

### Training loss every 10 epochs

|   epoch |   train_loss |
|--------:|-------------:|
|      10 |       1.7293 |
|      20 |       1.6204 |
|      30 |       1.4769 |
|      40 |       1.3027 |
|      50 |       1.117  |
|      60 |       0.9373 |
|      70 |       0.7675 |
|      80 |       0.6278 |
|      90 |       0.5179 |
|     100 |       0.4226 |
|     110 |       0.3709 |
|     120 |       0.3076 |
|     130 |       0.2749 |
|     140 |       0.2512 |
|     150 |       0.2177 |

### Test results

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |       0.938 |    1     |      0.968 |        30 |
| food_quality          |       1     |    0.967 |      0.983 |        30 |
| late_delivery         |       0.966 |    0.933 |      0.949 |        30 |
| payment_failure       |       1     |    1     |      1     |        30 |
| refund_status         |       0.933 |    0.933 |      0.933 |        30 |
| wrong_or_missing_item |       0.967 |    0.967 |      0.967 |        30 |
| macro avg             |       0.967 |    0.967 |      0.967 |       180 |

Training accuracy: 0.961; test accuracy: 0.967.

### Confusion matrix (rows = true, columns = predicted)

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               30 |              0 |               0 |                 0 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              28 |                 0 |               1 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              28 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |
