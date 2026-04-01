"""
model_ml.py
-----------
Traditional ML models: Random Forest and XGBoost.

These models treat each day as an independent sample using
technical indicators as features. They're fast to train,
interpretable, and great baselines for time-series prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib
import os


def train_random_forest(X_train, y_train, n_estimators: int = 200, random_state: int = 42):
    """
    Train a Random Forest regressor.

    Random Forest builds many decision trees on random subsets
    of the data, then averages their predictions to reduce overfitting.

    Args:
        X_train:      Training features (DataFrame or array)
        y_train:      Training targets
        n_estimators: Number of trees in the forest
        random_state: Seed for reproducibility

    Returns:
        Trained RandomForestRegressor model
    """
    print("🌲 Training Random Forest...")
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=10,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1        # Use all CPU cores
    )
    model.fit(X_train, y_train)
    print("✅ Random Forest training complete.")
    return model


def train_xgboost(X_train, y_train, n_estimators: int = 300, random_state: int = 42):
    """
    Train an XGBoost regressor.

    XGBoost is a gradient-boosted tree algorithm that builds trees
    sequentially, where each tree corrects the errors of the previous one.
    Often achieves better accuracy than Random Forest on tabular data.

    Args:
        X_train:      Training features
        y_train:      Training targets
        n_estimators: Number of boosting rounds
        random_state: Seed for reproducibility

    Returns:
        Trained XGBRegressor model
    """
    print("⚡ Training XGBoost...")
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbosity=0
    )
    model.fit(X_train, y_train)
    print("✅ XGBoost training complete.")
    return model


def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Evaluate a trained model and return key regression metrics.

    Metrics:
        RMSE: Root Mean Squared Error — penalizes large errors
        MAE:  Mean Absolute Error     — average absolute difference
        R²:   Coefficient of determination (1.0 = perfect fit)

    Returns:
        dict with keys: rmse, mae, r2, predictions
    """
    preds = model.predict(X_test)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)

    print(f"\n📊 {model_name} Results (on scaled data):")
    print(f"   RMSE : {rmse:.6f}")
    print(f"   MAE  : {mae:.6f}")
    print(f"   R²   : {r2:.4f}")

    return {"rmse": rmse, "mae": mae, "r2": r2, "predictions": preds}


def get_feature_importance(model, feature_names: list, model_name: str = "Model") -> pd.DataFrame:
    """
    Return a sorted DataFrame of feature importances.

    Works for both RandomForest and XGBoost (both expose `.feature_importances_`).
    Useful for understanding which indicators drive the predictions most.
    """
    importances = model.feature_importances_
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False)
    print(f"\n🔍 Top 5 features for {model_name}:")
    print(df.head(5).to_string(index=False))
    return df


def save_model(model, path: str):
    """Save a trained sklearn/XGBoost model to disk using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"💾 Model saved to {path}")


def load_model(path: str):
    """Load a previously saved model from disk."""
    model = joblib.load(path)
    print(f"📂 Model loaded from {path}")
    return model
