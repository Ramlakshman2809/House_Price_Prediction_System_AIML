"""
Main Pipeline Script
Executes the full ML pipeline for house price prediction.
"""

import os
import sys
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import preprocess_data, load_data
from src.feature_engineering import engineer_features
from src.model import (
    apply_log_transform,
    train_xgboost,
    evaluate_model,
    cross_validate_model,
    get_feature_importance,
    save_model
)
from src.utils import (
    get_project_root,
    get_data_path,
    get_model_path,
    print_section
)


def main():
    """Run the complete ML pipeline."""
    # Get project paths
    root = get_project_root()
    data_path = get_data_path('train.csv')
    model_path = get_model_path('house_price_model.pkl')

    print_section("Loading Data")
    df = load_data(data_path)

    print_section("Preprocessing Data")
    X = preprocess_data(df, target_col='SalePrice')
    y = df['SalePrice']

    print_section("Engineering Features")
    X = engineer_features(X)
    print(f"Features after engineering: {X.shape[1]}")

    print_section("Applying Log Transform")
    y_log = apply_log_transform(y)
    print(f"Original target - Mean: ${y.mean():,.0f}, Median: ${y.median():,.0f}")
    print(f"Log target - Mean: {y_log.mean():.3f}, Std: {y_log.std():.3f}")

    print_section("Training Model")
    model = train_xgboost(X, y_log)

    print_section("Evaluating Model")
    cv_metrics = cross_validate_model(model, X, y_log)
    metrics = evaluate_model(model, X, y_log)

    print_section("Feature Importance (Top 15)")
    importance = get_feature_importance(model, X.columns.tolist())
    print(importance.head(15).to_string(index=False))

    print_section("Saving Model")
    save_model(model, model_path)

    print_section("Pipeline Complete!")
    print(f"Model saved to: {model_path}")
    print(f"CV RMSE (log scale): {cv_metrics['cv_rmse_mean']:.4f}")
    print(f"R² Score: {metrics['r2']:.4f}")


if __name__ == "__main__":
    main()