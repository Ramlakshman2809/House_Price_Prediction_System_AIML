"""
Model Training Module
Handles XGBoost model training with hyperparameter tuning.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')


def apply_log_transform(y: np.ndarray) -> np.ndarray:
    """Apply log transformation to target variable."""
    return np.log1p(y)


def inverse_log_transform(y_log: np.ndarray) -> np.ndarray:
    """Inverse log transformation to get original scale."""
    return np.expm1(y_log)


def train_xgboost(X: pd.DataFrame, y: np.ndarray) -> xgb.XGBRegressor:
    """
    Train XGBoost model with hyperparameter tuning.

    Args:
        X: Feature matrix
        y: Target variable (should be log-transformed)

    Returns:
        Trained XGBoost model
    """
    print("Training XGBoost model...")

    # Define hyperparameter grid
    param_grid = {
        'n_estimators': [300, 500],
        'max_depth': [4, 6],
        'learning_rate': [0.05, 0.1],
        'min_child_weight': [1, 3],
        'subsample': [0.8],
        'colsample_bytree': [0.8]
    }

    # Base model
    base_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )

    # Grid search with cross-validation
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X, y)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV RMSE (log scale): {-grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def evaluate_model(model: xgb.XGBRegressor, X: np.ndarray, y: np.ndarray) -> dict:
    """
    Evaluate model performance.

    Args:
        model: Trained model
        X: Feature matrix
        y: Target variable (log-transformed)

    Returns:
        Dictionary with evaluation metrics
    """
    # Predictions
    y_pred = model.predict(X)

    # Metrics on log scale
    rmse_log = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)

    # Metrics on original scale
    y_original = inverse_log_transform(y)
    y_pred_original = inverse_log_transform(y_pred)
    rmse_original = np.sqrt(mean_squared_error(y_original, y_pred_original))

    metrics = {
        'rmse_log': rmse_log,
        'rmse_original': rmse_original,
        'r2': r2
    }

    print(f"RMSE (log scale): {rmse_log:.4f}")
    print(f"RMSE (original scale): ${rmse_original:,.2f}")
    print(f"R² Score: {r2:.4f}")

    return metrics


def get_feature_importance(model: xgb.XGBRegressor, feature_names: list) -> pd.DataFrame:
    """
    Get feature importance from trained model.

    Args:
        model: Trained XGBoost model
        feature_names: List of feature names

    Returns:
        DataFrame with feature importance
    """
    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False)

    return importance_df


def cross_validate_model(model: xgb.XGBRegressor, X: np.ndarray, y: np.ndarray) -> dict:
    """
    Perform cross-validation and return scores.

    Args:
        model: Model to validate
        X: Feature matrix
        y: Target variable

    Returns:
        Dictionary with CV scores
    """
    scores = cross_val_score(model, X, y, cv=5, scoring='neg_root_mean_squared_error')

    cv_metrics = {
        'cv_rmse_mean': -scores.mean(),
        'cv_rmse_std': scores.std()
    }

    print(f"CV RMSE (log scale): {-scores.mean():.4f} (+/- {scores.std():.4f})")

    return cv_metrics


def save_model(model: xgb.XGBRegressor, filepath: str) -> None:
    """Save trained model to file."""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> xgb.XGBRegressor:
    """Load trained model from file."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from {filepath}")
    return model


def create_model_pipeline(X_train: pd.DataFrame, y_train: np.ndarray) -> dict:
    """
    Complete model training pipeline.

    Args:
        X_train: Training features
        y_train: Training target (log-transformed)

    Returns:
        Dictionary with model and metadata
    """
    # Train model
    model = train_xgboost(X_train, y_train)

    # Cross-validation
    cv_metrics = cross_validate_model(model, X_train, y_train)

    # Feature importance
    importance_df = get_feature_importance(model, X_train.columns.tolist())

    pipeline = {
        'model': model,
        'cv_metrics': cv_metrics,
        'feature_importance': importance_df,
        'feature_names': X_train.columns.tolist()
    }

    return pipeline