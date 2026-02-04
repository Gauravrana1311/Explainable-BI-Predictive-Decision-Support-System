"""
Central configuration file for the entire project
"""
import os
from pathlib import Path

# ==================== PATHS ====================
# Base directory - where this file is located
BASE_DIR = Path(__file__).parent.absolute()

# Data directories
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
DATABASE_DIR = DATA_DIR / 'database'

# Output directories
OUTPUTS_DIR = BASE_DIR / 'outputs'
PLOTS_DIR = OUTPUTS_DIR / 'plots'
REPORTS_DIR = OUTPUTS_DIR / 'reports'

# Model directory
MODELS_DIR = BASE_DIR / 'models'

# Database path
DATABASE_PATH = DATABASE_DIR / 'business_intelligence.db'

# ==================== DATABASE SCHEMAS ====================
SALES_SCHEMA = {
    'transaction_id': 'TEXT PRIMARY KEY',
    'date': 'TEXT NOT NULL',
    'product_id': 'TEXT',
    'product_name': 'TEXT',
    'category': 'TEXT',
    'quantity': 'INTEGER',
    'unit_price': 'REAL',
    'sales': 'REAL',
    'region': 'TEXT',
    'customer_id': 'TEXT'
}

CUSTOMER_SCHEMA = {
    'customer_id': 'TEXT PRIMARY KEY',
    'customer_name': 'TEXT',
    'age': 'INTEGER',
    'gender': 'TEXT',
    'tenure_months': 'INTEGER',
    'total_purchases': 'INTEGER',
    'lifetime_value': 'REAL',
    'days_since_last_purchase': 'INTEGER',
    'churn_flag': 'INTEGER'
}

PRODUCT_SCHEMA = {
    'product_id': 'TEXT PRIMARY KEY',
    'product_name': 'TEXT',
    'category': 'TEXT',
    'cost': 'REAL',
    'price': 'REAL',
    'stock_quantity': 'INTEGER',
    'reorder_level': 'INTEGER'
}

# ==================== MODEL CONFIGURATIONS ====================
XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'eval_metric': 'logloss'
}

PROPHET_PARAMS = {
    'seasonality_mode': 'multiplicative',
    'yearly_seasonality': True,
    'weekly_seasonality': True,
    'daily_seasonality': False,
    'changepoint_prior_scale': 0.05
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'random_state': 42
}

# ==================== FEATURE ENGINEERING ====================
LAG_PERIODS = [1, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]
ROLLING_FUNCTIONS = ['mean', 'std', 'min', 'max']

# ==================== BUSINESS RULES ====================
INVENTORY_RULES = {
    'min_stock_ratio': 0.2,
    'max_stock_ratio': 0.9,
    'reorder_point': 0.3,
    'urgent_reorder_threshold': 0.15
}

CHURN_THRESHOLDS = {
    'high_risk': 0.7,
    'medium_risk': 0.5,
    'low_risk': 0.3
}

# ==================== CREATE DIRECTORIES ====================
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, DATABASE_DIR, 
                  MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

print(f"✅ Configuration loaded. Project root: {BASE_DIR}")
