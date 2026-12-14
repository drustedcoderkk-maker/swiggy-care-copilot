# Model registry

| File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv | Logistic regression (with scaler) | max_iter=1000 | 0.790 | 0.343 | 2026-12-13 |
| model_v2.pkl | data/processed/orders_model.csv | XGBoost (tuned) | subsample=0.8, n_estimators=200, max_depth=2, learning_rate=0.01 | 0.793 | 0.317 | 2026-12-13 |


F1 values are at the default 0.5 threshold. model_v2.pkl is used at RISK_THRESHOLD = 0.2 (see docs/modelling_report.md, section 7).