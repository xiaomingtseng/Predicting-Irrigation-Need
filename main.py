import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import log_loss
import lightgbm as lgb

# ── Data ──────────────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")

TARGET = "Irrigation_Need"
CAT_COLS = [
    "Soil_Type", "Crop_Type", "Crop_Growth_Stage", "Season",
    "Irrigation_Type", "Water_Source", "Mulching_Used", "Region",
]

# Encode categoricals
for col in CAT_COLS:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], ignore_index=True)
    le.fit(combined)
    train[col] = le.transform(train[col])
    test[col]  = le.transform(test[col])

# Encode target
label_enc = LabelEncoder()
y = label_enc.fit_transform(train[TARGET])          # Low/Medium/High → 0/1/2
feature_cols = [c for c in train.columns if c not in ("id", TARGET)]
X      = train[feature_cols]
X_test = test[feature_cols]

# ── Model ─────────────────────────────────────────────────────────────────────
lgb_params = dict(
    objective        = "multiclass",
    num_class        = 3,
    metric           = "multi_logloss",
    learning_rate    = 0.05,
    num_leaves       = 127,
    min_child_samples= 50,
    feature_fraction = 0.8,
    bagging_fraction = 0.8,
    bagging_freq     = 1,
    class_weight     = "balanced",
    n_jobs           = -1,
    verbosity        = -1,
    seed             = 42,
)

N_SPLITS  = 5
oof_preds = np.zeros((len(train), 3))
test_preds= np.zeros((len(test),  3))
cv        = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), 1):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y[tr_idx],      y[va_idx]

    ds_tr = lgb.Dataset(X_tr, y_tr, categorical_feature=CAT_COLS)
    ds_va = lgb.Dataset(X_va, y_va, categorical_feature=CAT_COLS, reference=ds_tr)

    model = lgb.train(
        lgb_params,
        ds_tr,
        num_boost_round    = 2000,
        valid_sets         = [ds_va],
        callbacks          = [
            lgb.early_stopping(100, verbose=False),
            lgb.log_evaluation(200),
        ],
    )

    oof_preds[va_idx]  = model.predict(X_va)
    test_preds        += model.predict(X_test) / N_SPLITS

    fold_loss = log_loss(y_va, oof_preds[va_idx])
    print(f"Fold {fold}  logloss={fold_loss:.5f}  best_iter={model.best_iteration}")

oof_loss = log_loss(y, oof_preds)
print(f"\nOOF logloss: {oof_loss:.5f}")

# ── Submission ────────────────────────────────────────────────────────────────
pred_labels = label_enc.inverse_transform(test_preds.argmax(axis=1))
submission  = pd.DataFrame({"id": test["id"], TARGET: pred_labels})
submission.to_csv("submission.csv", index=False)
print("Saved submission.csv")
