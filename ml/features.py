import numpy as np
import pandas as pd

# feature columns; order must be consistent between training and inference
FEATURE_COLS = [
    'core',
    'memory',
    'ssd',
    'nic',
    'hour_of_day',
    'day_of_trace',
]

TARGET_COL = 'log_duration'  # log1p(duration), use expm1() to convert back


def load_features(data_path, split_type='temporal'):
    # split_type: 'temporal' = honest online setting, 'random' = optimistic
    df = pd.read_csv(data_path)

    split_col = 'split' if split_type == 'temporal' else 'random_split'
    print(f"Split type: {split_type} (using column: '{split_col}')")

    train = df[df[split_col] == 'train'].copy()
    test  = df[df[split_col] == 'test'].copy()

    # test set must be sorted by starttime, schedulers require arrival order
    test = test.sort_values('starttime').reset_index(drop=True)

    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values
    X_test  = test[FEATURE_COLS].values
    y_test  = test[TARGET_COL].values

    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples:     {len(X_test):,}")

    return X_train, X_test, y_train, y_test, test


def predict_duration(model, X):
    # predicts duration in days, inverse of log1p transform applied during training
    return np.expm1(model.predict(X))