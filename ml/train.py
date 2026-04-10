import sys
import pickle
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ml.features import load_features, FEATURE_COLS

DATA_PATH  = BASE_DIR / "data" / "processed" / "jobs_clean.csv"
SPLIT_TYPE = "random"   # change to "temporal" to compare
MODEL_PATH = BASE_DIR / "models" / f"duration_model_{SPLIT_TYPE}.pkl"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


def evaluate(model, X_test, y_test, label="Model"):
    # converts predictions back from log scale to real days for interpretability
    preds_days = np.expm1(model.predict(X_test))
    true_days  = np.expm1(y_test)
    mae  = mean_absolute_error(true_days, preds_days)
    rmse = np.sqrt(mean_squared_error(true_days, preds_days))
    print(f"\n── {label} ──")
    print(f"MAE:  {mae:.4f} days  (~{mae*24:.2f} hours)")
    print(f"RMSE: {rmse:.4f} days (~{rmse*24:.2f} hours)")
    return mae, rmse


def train():
    print("=" * 60)
    print("STEP 1: Loading features")
    print("=" * 60)
    X_train, X_test, y_train, y_test, _ = load_features(
        DATA_PATH, split_type=SPLIT_TYPE
    )

    print("\n" + "=" * 60)
    print("STEP 2: Training Random Forest")
    print("=" * 60)
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1           # use all CPU cores
    )
    rf.fit(X_train, y_train)
    evaluate(rf, X_test, y_test, label="Random Forest")

    print("\n" + "=" * 60)
    print("STEP 3: Training Gradient Boosting")
    print("=" * 60)
    gb = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    gb.fit(X_train, y_train)
    evaluate(gb, X_test, y_test, label="Gradient Boosting")

    print("\n" + "=" * 60)
    print("STEP 4: Selecting best model")
    print("=" * 60)
    rf_mae, _ = evaluate(rf, X_test, y_test, label="Random Forest")
    gb_mae, _ = evaluate(gb, X_test, y_test, label="Gradient Boosting")
    best_model = rf if rf_mae < gb_mae else gb
    best_name  = "Random Forest" if rf_mae < gb_mae else "Gradient Boosting"
    print(f"\nBest model: {best_name}")

    print("\n" + "=" * 60)
    print("STEP 5: Feature importance")
    print("=" * 60)
    for feat, imp in sorted(zip(FEATURE_COLS, best_model.feature_importances_),
                            key=lambda x: x[1], reverse=True):
        print(f"  {feat:<15} {imp:.4f}  {'█' * int(imp * 50)}")

    print("\n" + "=" * 60)
    print("STEP 6: Saving best model")
    print("=" * 60)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Model saved to: {MODEL_PATH}")

    return best_model


if __name__ == "__main__":
    train()