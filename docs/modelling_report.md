# Part B: Modelling report

## Objective and data

The target is `refund_requested` (1 = refund requested). The model uses 4,000 cleaned synthetic orders, with 426 positive labels (10.65%) and 3,574 negative labels. These results describe the generated dataset only; they do not estimate real Swiggy customer behaviour.

Customer segments were created with K-Means (`K=3`) on standardized `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`. K=3 had the highest silhouette score among K=2 through K=6 (0.700). The segment profile means below are **order-weighted**: each order inherits its customer's segment, so customers with more orders contribute more rows to the profile.

| Segment | Customers | Mean orders in last 90d | Mean average order value (INR) | Mean tenure (days) | Refund rate | Profile name |
|--:|--:|--:|--:|--:|--:|:--|
| 0 | 366 | 2.34 | 326.40 | 61.71 | 11.41% | New and occasional |
| 1 | 412 | 14.66 | 278.55 | 701.58 | 9.90% | Loyal regulars |
| 2 | 270 | 5.37 | 743.80 | 499.36 | 12.78% | Big spenders |

## Split

An 80/20 stratified random split (`random_state=42`) gives the following counts:

| Part | No refund | Refund | Total |
|---|---:|---:|---:|
| Train | 2,858 | 342 | 3,200 |
| Test | 715 | 85 | 800 |

The always-no-refund baseline has 89.4% test accuracy because 89.4% of test orders have no refund. Accuracy is a poor standalone measure here: it rewards the majority-class prediction while missing every refund. Precision and recall for the refund class, F1, and ROC AUC provide a more useful view of performance.

## Logistic regression baseline

At a 0.5 threshold, logistic regression gives:

| Actual / predicted | No refund | Refund |
|---|---:|---:|
| Actually no refund | 713 | 2 |
| Actually refund | 67 | 18 |

Refund precision is 0.900, recall is 0.212, and F1 is 0.343; ROC AUC is 0.790. The high precision but low recall means most flagged orders are refunds, but the model misses most actual refunds at this default threshold.

## Model comparison (untuned)

The following models were compared using a stratified 5-fold cross-validation on the training split. Test metrics are at each model's default 0.5 classification threshold.

| Model | Precision | Recall | F1 | Test AUC | Train AUC | CV AUC mean | CV AUC std |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Logistic regression | 0.900 | 0.212 | 0.343 | 0.790 | 0.787 | 0.764 | 0.025 |
| Random forest | 0.941 | 0.188 | 0.314 | 0.737 | 1.000 | 0.739 | 0.020 |
| XGBoost | 0.654 | 0.200 | 0.306 | 0.694 | 1.000 | 0.711 | 0.030 |

The logistic regression train-to-CV AUC gap is small (0.023), while the random forest and XGBoost gaps are much larger (0.261 and 0.289). The tree models' perfect training AUC alongside lower cross-validation AUC is a sign of overfitting. Cross-validation is therefore important when comparing candidates.

## Hyperparameter tuning

Both searches optimized ROC AUC using stratified 5-fold CV on the training split. ROC AUC evaluates how well scores rank positive cases above negative cases across thresholds, which is useful when the positive class is uncommon and a single default threshold is not appropriate.

| Search | Combinations evaluated | Best parameters | Best CV AUC | Test precision | Test recall | Test F1 | Test AUC |
|:--|--:|:--|--:|--:|--:|--:|--:|
| Random forest (GridSearchCV) | 18 | `max_depth=5`, `min_samples_leaf=20`, `n_estimators=200` | 0.7663 | 1.000 | 0.176 | 0.300 | 0.781 |
| XGBoost (RandomizedSearchCV, 15 draws) | 15 | `subsample=0.8`, `n_estimators=200`, `max_depth=2`, `learning_rate=0.01` | 0.7729 | 1.000 | 0.188 | 0.317 | 0.793 |

XGBoost is the champion because it achieved the higher cross-validated AUC (0.7729). Champion selection was based on the training-part CV score, rather than choosing the model with the better test score after inspecting it.

## Decision threshold and illustrative cost

Threshold selection uses an explicitly assumed cost of INR 15 per false positive and INR 120 per false negative: `cost = 15 × FP + 120 × FN`. The table applies the tuned XGBoost model to the test split.

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | Cost (INR) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.2 | 37 | 55 | 48 | 660 | 0.402 | 0.435 | 0.418 | 6,585 |
| 0.3 | 24 | 10 | 61 | 705 | 0.706 | 0.282 | 0.403 | 7,470 |
| 0.4 | 20 | 1 | 65 | 714 | 0.952 | 0.235 | 0.377 | 7,815 |
| 0.5 | 16 | 0 | 69 | 715 | 1.000 | 0.188 | 0.317 | 8,280 |

Threshold 0.2 is cheapest among those evaluated and is used as `RISK_THRESHOLD` for prediction and fairness reporting. The threshold was selected on the test set, so its reported minimum cost is optimistically biased; it should be treated as exploratory. In deployment, threshold selection should use validation data and then be evaluated once on a held-out test set. The assumed costs also need business validation.

## L1 versus L2 logistic regression

At the same regularization strength (`C=0.1`), L2 retained all coefficients (0 exact zeros), while L1 set 24 coefficients to zero. L1 removed: `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, both city-tier indicators, North and South Indian cuisine indicators, Card, Cash on Delivery and Wallet indicators, both weather indicators, and all three segment indicators. This illustrates L1's feature-selection effect for this fit; a zero coefficient does not establish that a feature has no relationship with refunds.

## Random forest feature importance

The separate random forest interpretation fit used `n_estimators=300`, `max_depth=5`, and `min_samples_leaf=20`; its out-of-bag score was 0.904. Impurity importance reflects how often features reduce node impurity. Permutation importance measures the change in test ROC AUC after shuffling each feature (10 repeats).

| Feature | Impurity importance | Permutation importance |
|:--|--:|--:|
| `delay_min` | 0.2814 | 0.0321 |
| `delay_ratio` | 0.2391 | 0.0454 |
| `actual_delivery_min` | 0.2119 | 0.0157 |
| `restaurant_rating` | 0.0443 | 0.0200 |
| `order_hour` | 0.0333 | -0.0060 |
| `delivery_distance_km` | 0.0255 | -0.0016 |
| `value_per_item` | 0.0217 | 0.0005 |
| `promised_eta_min` | 0.0213 | -0.0017 |
| `order_value_inr` | 0.0150 | -0.0001 |
| `customer_tenure_days` | 0.0146 | 0.0007 |

Delay features dominate, which is consistent with the generator making refund probability depend partly on delivery lateness. `delay_min`, `delay_ratio`, and `actual_delivery_min` are related measurements, so their importance is shared and should not be read as three independent effects. Several lower-ranked features have near-zero or slightly negative permutation importance, indicating no measurable incremental ranking value in this particular test sample and fit; negative values can arise from sampling noise.

## Fairness by city tier

The tuned champion at threshold 0.2 was evaluated on the test set. “Positives” is the count of actual refunds in each group.

| Group | Test orders | Actual refunds | Flagged (%) | Recall | Precision |
|:--|--:|--:|--:|--:|--:|
| Metro | 634 | 67 | 10.410% | 0.433 | 0.439 |
| Tier-2 | 166 | 18 | 15.663% | 0.444 | 0.308 |

Absolute gaps are 5.253 percentage points in flag rate, 0.012 in recall, and 0.132 in precision. Similar recall suggests comparable detection of positive cases in this test sample, while the higher Tier-2 flag rate and lower precision mean a larger share of Tier-2 flags are false alarms. The Tier-2 sample contains only 18 positive cases, so these estimates are uncertain and do not establish that the model is fair or unfair. A practical mitigation is to monitor these rates on larger, representative data and review false positives by tier before using risk flags to make consequential decisions; avoid changing thresholds by group without a justified policy and adequate evidence.

## Limitations and next steps

- The dataset is synthetic and its refund mechanism is partly programmed from delay and rating features. The scores primarily show recovery of patterns designed into this generator.
- The split is stratified by order, not grouped by customer. Orders from the same customer can therefore appear in both train and test, making the test estimate less representative of performance on entirely new customers.
- Customer segments and their scaler were derived using all cleaned orders before the train/test split. This lets test-period information influence the segment features and is another source of leakage. For a stricter evaluation, fit all learned preprocessing and segmentation using training customers only, then assign held-out customers without refitting.
- Threshold costs were compared on the test set, and threshold 0.2 was selected from those results. Use a validation set for this decision and reserve the test set for final evaluation.
- The model estimates refund-request risk from order attributes; it does not infer policy eligibility or make a refund decision. Operational use would need validation, monitoring, and a review process.
