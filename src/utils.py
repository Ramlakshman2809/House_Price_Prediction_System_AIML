"""
Utility Functions
Helper functions for data loading, saving, and display.
"""

import pandas as pd
import numpy as np
import os
import json


def get_project_root() -> str:
    """Get the project root directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_directory(path: str) -> None:
    """Ensure a directory exists, create if it doesn't."""
    if not os.path.exists(path):
        os.makedirs(path)


def get_data_path(filename: str) -> str:
    """Get full path to data file."""
    root = get_project_root()
    return os.path.join(root, 'data', filename)


def get_model_path(filename: str = 'model.pkl') -> str:
    """Get full path to model file."""
    root = get_project_root()
    ensure_directory(os.path.join(root, 'models'))
    return os.path.join(root, 'models', filename)


def load_json(filepath: str) -> dict:
    """Load JSON configuration file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(data: dict, filepath: str) -> None:
    """Save dictionary to JSON file."""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def format_currency(value: float) -> str:
    """Format number as currency."""
    return f"${value:,.0f}"


def format_percentage(value: float) -> str:
    """Format number as percentage."""
    return f"{value * 100:.1f}%"


def display_correlation_with_target(df: pd.DataFrame, target_col: str, top_n: int = 15) -> pd.DataFrame:
    """
    Display features most correlated with target.

    Args:
        df: Input dataframe
        target_col: Target column name
        top_n: Number of top correlations to return

    Returns:
        DataFrame with correlations
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()[target_col].drop(target_col)
    correlations = correlations.sort_values(ascending=False).head(top_n)

    return pd.DataFrame({
        'Feature': correlations.index,
        'Correlation': correlations.values
    })


def get_default_house_features() -> dict:
    """Return default feature values for Streamlit app."""
    return {
        'OverallQual': 6,
        'GrLivArea': 1500,
        'TotalBsmtSF': 1000,
        'GarageCars': 2,
        'GarageArea': 400,
        'YearBuilt': 2000,
        'FullBath': 2,
        'TotRmsAbvGrd': 6,
        'Fireplaces': 1,
        'LotArea': 10000
    }


def validate_features(df: pd.DataFrame, required_features: list) -> tuple:
    """
    Validate that all required features are present.

    Args:
        df: Input dataframe
        required_features: List of required feature names

    Returns:
        Tuple of (is_valid, missing_features)
    """
    missing = [f for f in required_features if f not in df.columns]
    is_valid = len(missing) == 0

    return is_valid, missing


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}\n")


def create_prediction_explanation(prediction: float, feature_importance: pd.DataFrame) -> str:
    """Create a text explanation of the prediction."""
    top_features = feature_importance.head(5)['Feature'].tolist()

    explanation = f"""
Based on our model, the predicted house price is ${prediction:,.0f}.

Key factors influencing this prediction:
"""
    for i, feat in enumerate(top_features, 1):
        explanation += f"\n{i}. {feat}"

    return explanation