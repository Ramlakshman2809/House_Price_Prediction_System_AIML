"""
Feature Engineering Module
Creates new features to improve model performance.
"""

import pandas as pd
import numpy as np


def create_total_sf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create total square footage features."""
    # Total square footage (basement + above ground)
    if 'TotalBsmtSF' in df.columns and 'GrLivArea' in df.columns:
        df['TotalSF'] = df['TotalBsmtSF'] + df['GrLivArea']

    # Total porch area
    porch_cols = ['WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
    existing_porch_cols = [col for col in porch_cols if col in df.columns]
    if existing_porch_cols:
        df['TotalPorchSF'] = df[existing_porch_cols].sum(axis=1)

    return df


def create_age_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create age-related features."""
    current_year = 2026  # Based on project context

    # House age at sale
    if 'YearBuilt' in df.columns:
        df['HouseAge'] = current_year - df['YearBuilt']

    # Years since remodel
    if 'YearRemodAdd' in df.columns:
        df['YearsSinceRemod'] = current_year - df['YearRemodAdd']

    # Was remodeled?
    if 'YearRemodAdd' in df.columns and 'YearBuilt' in df.columns:
        df['WasRemodeled'] = (df['YearRemodAdd'] > df['YearBuilt']).astype(int)

    # Is new construction?
    if 'YrSold' in df.columns and 'YearBuilt' in df.columns:
        df['IsNew'] = (df['YrSold'] == df['YearBuilt']).astype(int)

    return df


def create_bathroom_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create bathroom-related features."""
    # Total bathrooms (weighted)
    bath_cols = ['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath']
    existing_bath_cols = [col for col in bath_cols if col in df.columns]

    if existing_bath_cols:
        df['TotalBathrooms'] = (
            df.get('FullBath', 0) +
            0.5 * df.get('HalfBath', 0) +
            df.get('BsmtFullBath', 0) +
            0.5 * df.get('BsmtHalfBath', 0)
        )

    return df


def create_garage_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create garage-related features."""
    # Garage score (combining garage cars and area)
    if 'GarageCars' in df.columns and 'GarageArea' in df.columns:
        df['GarageScore'] = df['GarageCars'] * df['GarageArea']

    # Has garage?
    if 'GarageArea' in df.columns:
        df['HasGarage'] = (df['GarageArea'] > 0).astype(int)

    return df


def create_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create quality-related features."""
    # Overall quality score (already exists, but create interactions)
    if 'OverallQual' in df.columns and 'GrLivArea' in df.columns:
        df['QualityArea'] = df['OverallQual'] * df['GrLivArea']

    # Quality * Age interaction
    if 'OverallQual' in df.columns and 'HouseAge' in df.columns:
        df['QualityAge'] = df['OverallQual'] * df['HouseAge']

    return df


def create_basement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create basement-related features."""
    # Has basement?
    if 'TotalBsmtSF' in df.columns:
        df['HasBasement'] = (df['TotalBsmtSF'] > 0).astype(int)

    # Basement finish ratio
    if 'BsmtFinSF1' in df.columns and 'TotalBsmtSF' in df.columns:
        df['BsmtFinRatio'] = df['BsmtFinSF1'] / (df['TotalBsmtSF'] + 1)

    return df


def create_lot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lot-related features."""
    # Lot area per room
    if 'LotArea' in df.columns and 'TotRmsAbvGrd' in df.columns:
        df['LotAreaPerRoom'] = df['LotArea'] / (df['TotRmsAbvGrd'] + 1)

    # Living area ratio
    if 'GrLivArea' in df.columns and 'LotArea' in df.columns:
        df['LivingAreaRatio'] = df['GrLivArea'] / (df['LotArea'] + 1)

    return df


def create_additional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional engineered features."""
    # Total rooms above ground
    if 'TotRmsAbvGrd' in df.columns:
        df['TotalRooms'] = df['TotRmsAbvGrd']

    # Has pool?
    if 'PoolArea' in df.columns:
        df['HasPool'] = (df['PoolArea'] > 0).astype(int)

    # Has fireplace?
    if 'Fireplaces' in df.columns:
        df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)

    # Has 2nd floor?
    if '2ndFlrSF' in df.columns:
        df['Has2ndFloor'] = (df['2ndFlrSF'] > 0).astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering transformations.

    Args:
        df: Input dataframe

    Returns:
        Dataframe with new engineered features
    """
    print("Engineering features...")

    df = create_total_sf_features(df)
    df = create_age_features(df)
    df = create_bathroom_features(df)
    df = create_garage_features(df)
    df = create_quality_features(df)
    df = create_basement_features(df)
    df = create_lot_features(df)
    df = create_additional_features(df)

    # Handle any infinities from division
    df = df.replace([np.inf, -np.inf], 0)

    # Fill any new NaN values
    df = df.fillna(0)

    print(f"Feature engineering complete. Shape: {df.shape}")
    print(f"New features added: {df.shape[1] - len([c for c in df.columns if c in df.columns])}")

    return df


def get_engineered_feature_names() -> list:
    """Return list of engineered feature names."""
    return [
        'TotalSF', 'TotalPorchSF', 'HouseAge', 'YearsSinceRemod',
        'WasRemodeled', 'IsNew', 'TotalBathrooms', 'GarageScore',
        'HasGarage', 'QualityArea', 'QualityAge', 'HasBasement',
        'BsmtFinRatio', 'LotAreaPerRoom', 'LivingAreaRatio',
        'TotalRooms', 'HasPool', 'HasFireplace', 'Has2ndFloor'
    ]