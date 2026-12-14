# Part B: Modelling report

All numbers below come from running `src/segments.py`, `src/train.py`, `src/tune.py`, `src/interpret.py` and `src/fairness.py` on the committed data (random_state=42 everywhere).

## 1. Customer segments

K-Means on the standardised columns `orders_last_90d`, `avg_order_value_inr` and `customer_tenure_days`, one row per customer (1,048 customers).

| K | inertia | silhouette |
|--:|--:|--:|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.30 | 0.5770 |
| 6 | 260.36 | 0.4918 |

**Choice of K.** I chose K = 3. Inertia falls steeply from K = 2 to K = 3 (1473.63 to 465.91) and only slowly afterwards, so the elbow is at 3. The silhouette score is also highest at K = 3 (0.7000), so both measures agree, and the three groups are easy to describe in business terms.

**Segment profile.** Means are per customer; the refund rate is per order.

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | refund rate (%) |
|--:|:--|--:|--:|--:|--:|--:|
| 0 | New and occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| 2 | Big spenders | 270 | 5.12 | 740.00 | 510.99 | 12.78 |

Refund rates differ by only about three points between segments, so segment is a weak signal on its own.

## 2. Train/test split

80/20 split, stratified on `refund_requested`, random_state=42.

| Part | No refund | Refund | Total | Refund rate |
|:--|--:|--:|--:|--:|
| Train | 2858 | 342 | 3200 | 10.69% |
| Test | 715 | 85 | 800 | 10.63% |

## 3. Baseline and the right metric

A model that always predicts "no refund" has test accuracy **0.894**. About 89% of orders are never refunded, so a model that flags nothing looks good on accuracy while catching zero refunds. Accuracy hides the missed refunds that actually cost money, so precision, recall, F1 and ROC AUC are used instead.

## 4. Logistic regression (test set, threshold 0.5)

The scaler is fitted on the training part only.

| | Predicted no refund | Predicted refund |
|:--|--:|--:|
| Actually no refund | 713 | 2 |
| Actually refund | 67 | 18 |

Precision 0.900, recall 0.212, F1 0.343, ROC AUC 0.790.

## 5. Model comparison with 5-fold stratified cross-validation (untuned)

| model | precision | recall | F1 | test AUC | train AUC | CV AUC mean | CV AUC std |
|:--|--:|--:|--:|--:|--:|--:|--:|
| logistic regression | 0.900 | 0.212 | 0.343 | 0.790 | 0.787 | 0.764 | 0.025 |
| random forest | 0.941 | 0.188 | 0.314 | 0.737 | 1.000 | 0.739 | 0.020 |
| XGBoost | 0.654 | 0.200 | 0.306 | 0.694 | 1.000 | 0.711 | 0.030 |

**Overfitting.** Logistic regression shows almost no overfitting: its train AUC is only 0.023 above its CV AUC (0.787 vs 0.764). The untuned random forest (gap 0.261) and XGBoost (gap 0.289) score 1.000 on the training data but only 0.739 and 0.711 on unseen folds, so both memorised the training set.

## 6. Tuning

Scoring metric: ROC AUC. With only about 11% refunds, accuracy barely moves, and F1 depends on a threshold. ROC AUC measures how well a model ranks risky orders above safe ones without fixing a threshold. All searches use 5-fold CV on the training part.

| | combinations evaluated | best_params_ | CV AUC | test precision | test recall | test F1 | test AUC |
|:--|--:|:--|--:|--:|--:|--:|--:|
| Random forest, GridSearchCV | 18 (3 x 3 x 2) | max_depth=5, min_samples_leaf=20, n_estimators=200 | 0.7663 | 1.000 | 0.176 | 0.300 | 0.781 |
| XGBoost, RandomizedSearchCV (n_iter=15) | 15 | subsample=0.8, n_estimators=200, max_depth=2, learning_rate=0.01 | 0.7729 | 1.000 | 0.188 | 0.317 | 0.793 |

The grid evaluates 18 combinations; the randomized search evaluates 15 of 108 possible ones. Tuning removed the overfitting for both models. **The champion is XGBoost, picked by cross-validated score (0.7729 vs 0.7663), not by test score.**

## 7. Decision threshold with cost

Cost model: each false positive costs INR 15, each false negative costs INR 120. Champion = tuned XGBoost, test set.

| threshold | TP | FP | FN | TN | precision | recall | F1 | cost (INR) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.2 | 37 | 55 | 48 | 660 | 0.402 | 0.435 | 0.418 | 6585 |
| 0.3 | 24 | 10 | 61 | 705 | 0.706 | 0.282 | 0.403 | 7470 |
| 0.4 | 20 | 1 | 65 | 714 | 0.952 | 0.235 | 0.377 | 7815 |
| 0.5 | 16 | 0 | 69 | 715 | 1.000 | 0.188 | 0.317 | 8280 |

The cheapest threshold is **0.2**, so `RISK_THRESHOLD = 0.2` in `src/predict.py`. A missed refund costs eight times as much as a false alarm, so flagging more orders pays off. This threshold was chosen on the test set, so its cost is slightly optimistic.

## 8. Regularization: L1 vs L2

Both models: logistic regression on standardised features, C = 0.1. L1 used solver `liblinear` with `l1_ratio=1` (this scikit-learn version has no `penalty` argument, and the default `lbfgs` does not support L1).

- L2: **0** coefficients exactly zero.
- L1: **24** coefficients exactly zero.
- Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

L2 only shrinks coefficients, while L1 sets the weakest ones to zero and so selects features.

## 9. Random forest: importance

Random forest (max_depth=5, min_samples_leaf=20, 300 trees): out-of-bag score **0.9044**.

| feature | impurity importance | permutation importance (test, ROC AUC) |
|:--|--:|--:|
| delay_min | 0.2814 | 0.0321 |
| delay_ratio | 0.2391 | 0.0454 |
| actual_delivery_min | 0.2119 | 0.0157 |
| restaurant_rating | 0.0443 | 0.0200 |
| order_hour | 0.0333 | -0.0060 |
| delivery_distance_km | 0.0255 | -0.0016 |
| value_per_item | 0.0217 | 0.0005 |
| promised_eta_min | 0.0213 | -0.0017 |
| order_value_inr | 0.0150 | -0.0001 |
| customer_tenure_days | 0.0146 | 0.0007 |

**Business sense.** Yes. The top features are the delay measures and the restaurant rating, which matches the idea that late deliveries and poor restaurants cause refund requests, and the EDA correlations. The three delay columns carry overlapping information, so their importance is shared between them.

**No real signal.** Permutation importance is zero or negative for order_hour, delivery_distance_km, promised_eta_min, order_value_inr, value_per_item and customer_tenure_days, so shuffling them does not hurt the model. Their positive impurity importance is a known artefact of that measure on noisy or continuous columns. (Permutation importance is for reporting only; nothing was chosen from it.)

## 10. Fairness check

Champion (model_v2) at RISK_THRESHOLD = 0.2, test set, groups by `city_tier`.

| group | orders | refunds (positives) | share flagged (%) | recall | precision |
|:--|--:|--:|--:|--:|--:|
| Metro | 634 | 67 | 10.41 | 0.433 | 0.439 |
| Tier-2 | 166 | 18 | 15.66 | 0.444 | 0.308 |
| absolute gap | | | 5.25 | 0.012 | 0.132 |

- **Demographic parity (share flagged), gap 5.25 points:** acceptable but worth monitoring. Tier-2 orders really are slower in this data, and the model relies on delay, so part of the gap reflects real risk.
- **Recall (equalized odds), gap 0.012:** acceptable. The model finds refunds about equally well in both groups.
- **Precision (equalized odds), gap 0.132:** a moderate concern, since more Tier-2 alerts are false alarms.
- **Mitigation I would try:** choose a separate decision threshold for each city tier on a validation set so precision is more equal, or reweight Tier-2 orders during training.
- **Caution:** Tier-2 has only 18 positive test orders, so one or two orders change these numbers a lot. The gaps are indicative only.

## 11. Versioning

`models/model_v1.pkl` (logistic regression, best untuned baseline) and `models/model_v2.pkl` (tuned XGBoost champion) are listed in `models/model_registry.md`. `load_model("v1")` and `load_model("v2")` load them.