# House Price Prediction System

A professional machine learning portfolio project that predicts house prices using the Kaggle House Prices dataset. This end-to-end ML pipeline demonstrates data preprocessing, feature engineering, model training, and deployment with a Streamlit dashboard.

## Project Overview

This project builds a robust regression model to predict house sale prices based on various property features. It showcases practical ML engineering skills including data cleaning, feature engineering, hyperparameter tuning, and building interactive dashboards.

## Business Value & Real Estate Insights

### Key Factors That Drive House Prices

Based on our model analysis, the following features have the strongest impact on sale price:

1. **Overall Quality (OverallQual)** - The most important predictor. Homes with higher quality ratings command significantly higher prices.

2. **Ground Living Area (GrLivArea)** - Square footage of above-ground living space is highly correlated with price. Larger homes sell for more.

3. **Neighborhood** - Location matters greatly. Premium neighborhoods like Northridge Heights, Stone Brook, and Northridge see prices 20-40% above average.

4. **Age & Condition** - Newly built homes or recently renovated properties command premium prices.

5. **Garage Features** - Both garage size and garage quality contribute significantly to value.

6. **Kitchen Quality** - Homes with excellent kitchens see substantially higher sale prices.

7. **Total Bathrooms** - More bathrooms, especially full baths, increase home value.

### Business Applications

- **Real Estate Agents**: Provide quick price estimates for clients
- **Home Sellers**: Set competitive asking prices
- **Home Buyers**: Evaluate if a property is priced appropriately
- **Investors**: Identify undervalued properties in good neighborhoods

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Data Processing | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Machine Learning | scikit-learn, XGBoost |
| Dashboard | Streamlit |
| Environment | Jupyter Notebook |

## Getting Started

### Prerequisites

- Python 3.9 or higher
- pip or conda package manager

### Installation

1. Clone the repository or navigate to the project directory:

```bash
cd house_price_prediction
```

2. Create a virtual environment (recommended):

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n house_price python=3.9
conda activate house_price
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Download the dataset:

Place the `train.csv` file from [Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) into the `data/` directory.

### Running the Project

#### Option 1: Run the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

#### Option 2: Run the Main Pipeline

```bash
python main.py
```

This will train the model and save predictions.

#### Option 3: Explore the Jupyter Notebooks

```bash
jupyter notebook notebooks/eda_and_feature_engineering.ipynb
```

## Project Structure

```
house_price_prediction/
├── data/                      # Dataset directory
│   └── train.csv             # Training data (Kaggle dataset)
├── notebooks/                # Jupyter notebooks
│   └── eda_and_feature_engineering.ipynb
├── src/                      # Source modules
│   ├── __init__.py
│   ├── preprocessing.py      # Data cleaning & preprocessing
│   ├── feature_engineering.py  # Feature creation
│   ├── model.py             # Model training & evaluation
│   └── utils.py             # Helper utilities
├── app/                      # Dashboard application
│   └── streamlit_app.py
├── main.py                   # Main pipeline script
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Model Performance

| Metric | Value |
|--------|-------|
| Cross-Validation RMSE (log scale) | ~0.14 |
| R² Score (CV) | ~0.88 |
| Test Set Performance | See results below |

### Feature Importance (Top 10)

1. OverallQual
2. GrLivArea
3. Neighborhood
4. TotalBsmtSF
5. GarageCars
6. GarageArea
7. YearBuilt
8. KitchenQual
9. TotalBathrooms
10. FireplaceQu

## Features

- **Data Preprocessing**: Handles missing values, categorical encoding, outlier removal
- **Feature Engineering**: Creates 10+ new features (TotalSF, HouseAge, TotalBathrooms, etc.)
- **XGBoost Model**: Gradient boosting with hyperparameter tuning
- **Log Transformation**: Applied to target variable for better distribution
- **Interactive Dashboard**: Streamlit app with predictions and what-if analysis
- **Feature Importance Visualization**: Understand what drives prices

## License

This project is for educational purposes.

## Acknowledgments

- Dataset: [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- Inspired by top solutions in the Kaggle competition