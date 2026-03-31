"""
Data Preprocessing Module
Handles data cleaning, missing value imputation, and encoding.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def load_data(filepath: str) -> pd.DataFrame:
    """Load the training data from CSV."""
    df = pd.read_csv(filepath)
    print(f"Loaded data with shape: {df.shape}")
    return df


def identify_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Identify and report missing values in the dataset."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Missing %': missing_pct
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)
    return missing_df


def drop_columns_with_high_missing(df: pd.DataFrame, threshold: float = 80.0) -> pd.DataFrame:
    """Drop columns with missing percentage above threshold."""
    missing_pct = (df.isnull().sum() / len(df)) * 100
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()

    if cols_to_drop:
        print(f"Dropping columns with >{threshold}% missing: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)

    return df


def impute_numeric_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values for numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            # Use median for robustness
            df[col] = df[col].fillna(df[col].median())

    return df


def impute_categorical_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values for categorical columns."""
    categorical_cols = df.select_dtypes(include=['object']).columns

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            # Use 'None' or mode depending on the column
            if col in ['Alley', 'PoolQC', 'Fence', 'Misc Feature']:
                # These features having null often means "No feature"
                df[col] = df[col].fillna('None')
            else:
                df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown')

    return df


def encode_categorical(df: pd.DataFrame, target_col: str = 'SalePrice') -> tuple:
    """Encode categorical variables using Label Encoding."""
    df_encoded = df.copy()

    categorical_cols = df_encoded.select_dtypes(include=['object']).columns

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        label_encoders[col] = le

    return df_encoded, label_encoders


def remove_outliers(df: pd.DataFrame, target_col: str = 'SalePrice') -> pd.DataFrame:
    """Remove extreme outliers from training data."""
    # Remove extreme GrLivArea outliers (known issue in this dataset)
    if 'GrLivArea' in df.columns and target_col in df.columns:
        df = df[~((df['GrLivArea'] > 4000) & (df[target_col] < 300000))]
        print(f"Removed {len(df) - len(df)} outliers based on GrLivArea")

    return df


def preprocess_data(df: pd.DataFrame, target_col: str = 'SalePrice') -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Args:
        df: Input dataframe
        target_col: Name of target column

    Returns:
        Preprocessed dataframe ready for modeling
    """
    print("Starting preprocessing...")

    # Store target
    if target_col in df.columns:
        y = df[target_col]
        df = df.drop(columns=[target_col])

    # Drop ID column if present
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])

    # Remove outliers
    df = remove_outliers(df, target_col)

    # Drop columns with high missing values
    df = drop_columns_with_high_missing(df, threshold=80.0)

    # Impute missing values
    df = impute_numeric_missing(df)
    df = impute_categorical_missing(df)

    # Encode categorical variables
    df, _ = encode_categorical(df)

    print(f"Preprocessing complete. Final shape: {df.shape}")

    return df


def get_feature_names(df: pd.DataFrame) -> list:
    """Return list of feature names."""
    return df.columns.tolist()