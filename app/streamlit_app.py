"""
House Price Prediction Dashboard
Professional Streamlit app for house price prediction with what-if analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import pickle
import os
import sys

# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, project_root)

from src.preprocessing import preprocess_data, load_data
from src.feature_engineering import engineer_features
from src.model import apply_log_transform, inverse_log_transform

# Define paths
DATA_PATH = os.path.join(project_root, 'data', 'train.csv')
MODEL_PATH = os.path.join(project_root, 'models', 'house_price_model.pkl')


# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1e3a5f;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c5282;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3182ce;
    }
    .success-message {
        background-color: #c6f6d5;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #38a169;
    }
    .info-box {
        background-color: #bee3f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3182ce;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_trained_model():
    """Load the trained model."""
    # If model doesn't exist, train a new one
    if not os.path.exists(MODEL_PATH):
        st.warning("Model not found. Training new model...")
        return train_new_model()
    else:
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)


@st.cache_data
def train_new_model():
    """Train a new model if none exists."""
    if not os.path.exists(DATA_PATH):
        st.error("Data file not found. Please add train.csv to the data folder.")
        return None

    # Load and preprocess data
    df = pd.read_csv(DATA_PATH)
    X = preprocess_data(df, target_col='SalePrice')
    y = df['SalePrice']

    # Engineer features
    X = engineer_features(X)

    # Log transform target
    y_log = apply_log_transform(y)

    # Train model
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y_log)

    return model


@st.cache_data
def get_feature_names():
    """Get feature names used by the model."""
    if not os.path.exists(DATA_PATH):
        return None

    df = pd.read_csv(DATA_PATH)
    X = preprocess_data(df, target_col='SalePrice')
    X = engineer_features(X)

    return X.columns.tolist()


def get_default_features():
    """Return default feature values (without UI widgets)."""
    return {
        'OverallQual': 6,
        'GrLivArea': 1500,
        'TotalBsmtSF': 1000,
        'GarageCars': 2,
        'GarageArea': 400,
        'YearBuilt': 2000,
        'YearRemodAdd': 2000,
        'FullBath': 2,
        'HalfBath': 0,
        'TotRmsAbvGrd': 6,
        'Neighborhood': 'NAmes',
        'LotArea': 10000,
        'Fireplaces': 1,
        'PoolArea': 0,
        'WoodDeckSF': 0,
        'OpenPorchSF': 0,
        'BsmtFullBath': 0,
        'BsmtHalfBath': 0,
        '2ndFlrSF': 0,
        'BsmtFinSF1': 0,
        'YrSold': 2026,
        'ExterQual': 3,
        'KitchenQual': 3,
        'HeatingQC': 3
    }


def get_user_input():
    """Create input fields for house features."""
    st.markdown('<p class="sub-header">Enter House Features</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Quality & Size")
        overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 6, key="overall_qual")
        gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", 500, 5000, 1500, key="gr_liv_area")
        total_bsmt_sf = st.number_input("Total Basement SF", 0, 3000, 1000, key="total_bsmt_sf")
        garage_cars = st.selectbox("Garage Cars", [0, 1, 2, 3, 4], key="garage_cars")
        garage_area = st.number_input("Garage Area (sq ft)", 0, 1500, 400, key="garage_area")

    with col2:
        st.markdown("### Age & Rooms")
        year_built = st.number_input("Year Built", 1800, 2026, 2000, key="year_built")
        year_remod = st.number_input("Year Remodeled", 1800, 2026, 2000, key="year_remod")
        full_bath = st.selectbox("Full Bathrooms", [1, 2, 3, 4], key="full_bath")
        half_bath = st.selectbox("Half Bathrooms", [0, 1, 2], key="half_bath")
        tot_rms = st.selectbox("Total Rooms Above Ground", [3, 4, 5, 6, 7, 8, 9, 10], key="tot_rms")

    with col3:
        st.markdown("### Location & Features")
        neighborhood = st.selectbox(
            "Neighborhood",
            ["CollgCr", "Veenker", "Crawfor", "NoRidge", "Somerst", "NWAmes",
             "OldTown", "BrkSide", "Sawyer", "NridgHt", "NAmes", "Mitchel",
             "SawyerW", "IDOTRR", " MeadowV", "Edwards", "Timber", "StoneBr",
             "ClearCr", "Blmngtn", "BrDale", "NPkVill", "Blueste"],
            key="neighborhood"
        )
        lot_area = st.number_input("Lot Area (sq ft)", 1000, 100000, 10000, key="lot_area")
        fireplaces = st.selectbox("Fireplaces", [0, 1, 2, 3], key="fireplaces")
        pool_area = st.number_input("Pool Area (sq ft)", 0, 800, 0, key="pool_area")

    return {
        'OverallQual': overall_qual,
        'GrLivArea': gr_liv_area,
        'TotalBsmtSF': total_bsmt_sf,
        'GarageCars': garage_cars,
        'GarageArea': garage_area,
        'YearBuilt': year_built,
        'YearRemodAdd': year_remod,
        'FullBath': full_bath,
        'HalfBath': half_bath,
        'TotRmsAbvGrd': tot_rms,
        'Neighborhood': neighborhood,
        'LotArea': lot_area,
        'Fireplaces': fireplaces,
        'PoolArea': pool_area,
        'WoodDeckSF': 0,
        'OpenPorchSF': 0,
        'BsmtFullBath': 0,
        'BsmtHalfBath': 0,
        '2ndFlrSF': 0,
        'BsmtFinSF1': 0,
        'YrSold': 2026,
        'ExterQual': 3,
        'KitchenQual': 3,
        'HeatingQC': 3
    }


def create_input_dataframe(input_dict):
    """Convert user input to DataFrame with proper columns."""
    df = pd.DataFrame([input_dict])

    # Encode Neighborhood (use a simple mapping based on common neighborhoods)
    neighborhood_mapping = {
        'CollgCr': 5, 'Veenker': 21, 'Crawfor': 6, 'NoRidge': 11, 'Somerst': 17,
        'NWAmes': 12, 'OldTown': 13, 'BrkSide': 4, 'Sawyer': 16, 'NridgHt': 10,
        'NAmes': 0, 'Mitchel': 9, 'SawyerW': 18, 'IDOTRR': 8, ' MeadowV': 7,
        'Edwards': 7, 'Timber': 19, 'StoneBr': 20, 'ClearCr': 3, 'Blmngtn': 2,
        'BrDale': 1, 'NPkVill': 14, 'Blueste': 15
    }
    if 'Neighborhood' in df.columns:
        df['Neighborhood'] = df['Neighborhood'].map(neighborhood_mapping).fillna(0).astype(int)

    # Add default values for other features
    required_features = get_feature_names()
    if required_features:
        for feat in required_features:
            if feat not in df.columns:
                df[feat] = 0

    # Engineer features
    df = engineer_features(df)

    return df


def plot_feature_importance(model, feature_names):
    """Create feature importance chart."""
    importance = model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis', ax=ax)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title('Top 15 Feature Importance', fontsize=14, fontweight='bold')

    # Add value labels
    for i, v in enumerate(importance_df['Importance']):
        ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    return fig


def main():
    """Main Streamlit app."""

    # Header
    st.markdown('<p class="main-header">🏠 House Price Prediction</p>', unsafe_allow_html=True)
    st.markdown("---")

    # Sidebar
    st.sidebar.title("About")
    st.sidebar.info(
        """
        **House Price Predictor** uses machine learning to predict house prices
        based on various property features.

        **Model**: XGBoost Regressor
        **Features**: 80+ engineered features
        """
    )

    # Load model
    model = load_trained_model()

    if model is None:
        st.error("Could not load or train model. Please ensure train.csv is in the data folder.")
        return

    # Get feature names
    feature_names = get_feature_names()

    # Main content
    tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Feature Importance", "🔍 What-If Analysis"])

    with tab1:
        col_left, col_right = st.columns([1, 1])

        with col_left:
            input_data = get_user_input()

        with col_right:
            st.markdown("### Prediction Result")

            if st.button("Predict Price", type="primary", width='stretch'):
                # Create input dataframe
                input_df = create_input_dataframe(input_data)

                # Make prediction
                prediction_log = model.predict(input_df[feature_names])
                prediction = inverse_log_transform(prediction_log)[0]

                # Display result
                st.markdown(f"""
                <div class="success-message">
                    <h2 style="text-align: center; color: #22543d;">${prediction:,.0f}</h2>
                    <p style="text-align: center;">Estimated House Price</p>
                </div>
                """, unsafe_allow_html=True)

                # Show prediction context
                with st.expander("See prediction details"):
                    st.write(f"**Log-transformed prediction**: {prediction_log[0]:.4f}")
                    st.write(f"**Confidence range**: ${prediction * 0.85:,.0f} - ${prediction * 1.15:,.0f}")

            else:
                st.markdown("""
                <div class="info-box">
                    <p>👈 Enter house features on the left and click <b>Predict Price</b> to get an estimate.</p>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        st.markdown("### Feature Importance Analysis")

        st.markdown("""
        This chart shows which features have the biggest impact on house prices
        according to our XGBoost model.
        """)

        # Plot feature importance
        fig = plot_feature_importance(model, feature_names)
        st.pyplot(fig)

        # Key insights
        st.markdown("### Key Insights")
        st.success("""
        **Top 5 Price Drivers:**
        1. **Overall Quality** - Quality rating is the strongest predictor
        2. **Living Area** - Square footage matters significantly
        3. **Neighborhood** - Location heavily influences price
        4. **Year Built** - Newer homes command higher prices
        5. **Garage** - Both size and cars matter
        """)

    with tab3:
        st.markdown("### What-If Analysis")

        st.markdown("Explore how different features affect the predicted price:")

        col1, col2 = st.columns(2)

        with col1:
            base_quality = st.slider("What if Overall Quality changes?", 1, 10, 6, key="whatif_quality")
            base_area = st.slider("What if Living Area changes? (sq ft)", 500, 5000, 1500, key="whatif_area")

        with col2:
            base_age = 2026 - st.slider("What if Year Built changes?", 1900, 2026, 2000, key="whatif_age")
            base_garage = st.selectbox("What if Garage Cars changes?", [0, 1, 2, 3, 4], index=2, key="whatif_garage")

        # Create scenario using default features + user modifications
        scenario = get_default_features()
        scenario['OverallQual'] = base_quality
        scenario['GrLivArea'] = base_area
        scenario['YearBuilt'] = 2026 - base_age
        scenario['GarageCars'] = base_garage

        # Predict for scenario
        scenario_df = create_input_dataframe(scenario)
        scenario_pred_log = model.predict(scenario_df[feature_names])
        scenario_pred = inverse_log_transform(scenario_pred_log)[0]

        # Compare with default
        default_input = get_default_features()
        default_df = create_input_dataframe(default_input)
        default_pred_log = model.predict(default_df[feature_names])
        default_pred = inverse_log_transform(default_pred_log)[0]

        # Display comparison
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.metric("Default Prediction", f"${default_pred:,.0f}")

        with col_b:
            st.metric("Scenario Prediction", f"${scenario_pred:,.0f}", delta=int(scenario_pred - default_pred))

        with col_c:
            change_pct = ((scenario_pred - default_pred) / default_pred) * 100
            st.metric("Change", f"{change_pct:+.1f}%")

        st.markdown("---")

        # Multiple scenarios comparison
        st.markdown("#### Compare Multiple Scenarios")

        scenarios = {
            "Starter Home": {'OverallQual': 4, 'GrLivArea': 1000, 'YearBuilt': 1970, 'GarageCars': 1},
            "Family Home": {'OverallQual': 6, 'GrLivArea': 1800, 'YearBuilt': 2000, 'GarageCars': 2},
            "Luxury Home": {'OverallQual': 8, 'GrLivArea': 3000, 'YearBuilt': 2015, 'GarageCars': 3},
            "Premium Estate": {'OverallQual': 10, 'GrLivArea': 4500, 'YearBuilt': 2020, 'GarageCars': 4}
        }

        scenario_results = []
        for name, params in scenarios.items():
            test_input = get_default_features()
            test_input.update(params)
            test_df = create_input_dataframe(test_input)
            pred_log = model.predict(test_df[feature_names])
            pred = inverse_log_transform(pred_log)[0]
            scenario_results.append({'Scenario': name, 'Predicted Price': pred})

        results_df = pd.DataFrame(scenario_results)

        # Bar chart
        fig2, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(results_df['Scenario'], results_df['Predicted Price'], color=['#4a5568', '#3182ce', '#38a169', '#d69e2e'])
        ax.set_xlabel('Scenario', fontsize=12)
        ax.set_ylabel('Predicted Price ($)', fontsize=12)
        ax.set_title('Price Comparison Across Scenarios', fontsize=14, fontweight='bold')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height, f'${height:,.0f}',
                   ha='center', va='bottom', fontsize=10)

        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig2)

        # Show data
        st.dataframe(results_df.style.format({'Predicted Price': '${:,.0f}'}), width='stretch')


if __name__ == "__main__":
    main()