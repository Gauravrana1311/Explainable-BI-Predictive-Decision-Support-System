"""
Machine learning models for predictive analytics [web:16][web:19]
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
import joblib
from pathlib import Path

# Prophet for time series forecasting
from prophet import Prophet

# Scikit-learn models and utilities
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# XGBoost
import xgboost as xgb

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesForecaster:
    """Prophet-based time series forecasting [web:6][web:9]"""
    
    def __init__(self, seasonality_mode: str = 'multiplicative'):
        self.model = None
        self.seasonality_mode = seasonality_mode
        self.forecast = None
        
    def prepare_data(self, df: pd.DataFrame, 
                    date_col: str, 
                    target_col: str) -> pd.DataFrame:
        """
        Prepare data in Prophet format (ds, y)
        
        Args:
            df: Input DataFrame
            date_col: Date column name
            target_col: Target variable column name
            
        Returns:
            DataFrame in Prophet format
        """
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        return prophet_df
        
    def train(self, df: pd.DataFrame, 
             yearly_seasonality: bool = True,
             weekly_seasonality: bool = True,
             daily_seasonality: bool = False,
             holidays: Optional[pd.DataFrame] = None):
        """
        Train Prophet model
        
        Args:
            df: DataFrame with 'ds' and 'y' columns
            yearly_seasonality: Enable yearly seasonality
            weekly_seasonality: Enable weekly seasonality
            daily_seasonality: Enable daily seasonality
            holidays: DataFrame with holiday dates
        """
        self.model = Prophet(
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
            holidays=holidays
        )
        
        self.model.fit(df)
        logger.info("Prophet model trained successfully")
        
    def predict(self, periods: int, freq: str = 'D') -> pd.DataFrame:
        """
        Generate future predictions
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency ('D', 'W', 'M', 'Y')
            
        Returns:
            DataFrame with predictions
        """
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        self.forecast = self.model.predict(future)
        logger.info(f"Generated forecast for {periods} periods")
        return self.forecast
        
    def evaluate(self, test_df: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate model on test data
        
        Args:
            test_df: Test DataFrame with 'ds' and 'y' columns
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Get predictions for test period
        forecast = self.model.predict(test_df[['ds']])
        
        y_true = test_df['y'].values
        y_pred = forecast['yhat'].values
        
        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
            'R2': r2_score(y_true, y_pred)
        }
        
        logger.info(f"Model evaluation: RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}")
        return metrics
        
    def plot_forecast(self):
        """Plot forecast with components"""
        if self.model and self.forecast is not None:
            fig1 = self.model.plot(self.forecast)
            fig2 = self.model.plot_components(self.forecast)
            return fig1, fig2
        else:
            logger.warning("No forecast available to plot")
            return None
            
    def save_model(self, path: Path):
        """Save trained model"""
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
        
    def load_model(self, path: Path):
        """Load trained model"""
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")


class ChurnClassifier:
    """XGBoost-based churn prediction classifier [web:16][web:19]"""
    
    def __init__(self, **params):
        self.model = xgb.XGBClassifier(**params)
        self.feature_importance = None
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
             eval_set: Optional[List] = None):
        """
        Train XGBoost classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
            eval_set: Evaluation set for early stopping
        """
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=10 if eval_set else None,
            verbose=False
        )
        
        # Extract feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("XGBoost classifier trained successfully")
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions"""
        return self.model.predict(X)
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate prediction probabilities"""
        return self.model.predict_proba(X)
        
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Evaluate classifier performance
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='weighted'),
            'Recall': recall_score(y_test, y_pred, average='weighted'),
            'F1': f1_score(y_test, y_pred, average='weighted')
        }
        
        logger.info(f"Classifier evaluation: Accuracy={metrics['Accuracy']:.3f}, "
                   f"F1={metrics['F1']:.3f}")
        
        # Add classification report
        metrics['classification_report'] = classification_report(y_test, y_pred)
        metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred)
        
        return metrics
        
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance DataFrame"""
        return self.feature_importance
        
    def save_model(self, path: Path):
        """Save trained model"""
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
        
    def load_model(self, path: Path):
        """Load trained model"""
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")


class RevenueRegressor:
    """Revenue estimation using ensemble methods"""
    
    def __init__(self, model_type: str = 'xgboost', **params):
        """
        Initialize regressor
        
        Args:
            model_type: 'xgboost', 'random_forest', or 'linear'
            **params: Model hyperparameters
        """
        if model_type == 'xgboost':
            self.model = xgb.XGBRegressor(**params)
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(**params)
        elif model_type == 'linear':
            self.model = LinearRegression(**params)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
            
        self.model_type = model_type
        self.feature_importance = None
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Train regression model"""
        self.model.fit(X_train, y_train)
        
        # Extract feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
        logger.info(f"{self.model_type} regressor trained successfully")
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions"""
        return self.model.predict(X)
        
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Evaluate regressor performance
        
        Args:
            X_test: Test features
            y_test: Test target values
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'MAE': mean_absolute_error(y_test, y_pred),
            'R2': r2_score(y_test, y_pred),
            'MAPE': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        logger.info(f"Regressor evaluation: RMSE={metrics['RMSE']:.2f}, "
                   f"R2={metrics['R2']:.3f}")
        
        return metrics
        
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance DataFrame"""
        return self.feature_importance
        
    def save_model(self, path: Path):
        """Save trained model"""
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
        
    def load_model(self, path: Path):
        """Load trained model"""
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")


# Example usage
if __name__ == "__main__":
    # Time Series Forecasting Example
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    sales = np.random.normal(1000, 200, 365) + np.sin(np.arange(365) * 2 * np.pi / 7) * 100
    
    df = pd.DataFrame({'ds': dates, 'y': sales})
    
    # Split data
    train_size = int(len(df) * 0.8)
    train_df = df[:train_size]
    test_df = df[train_size:]
    
    # Train Prophet model
    forecaster = TimeSeriesForecaster()
    forecaster.train(train_df)
    
    # Predict
    forecast = forecaster.predict(periods=len(test_df))
    
    # Evaluate
    metrics = forecaster.evaluate(test_df)
    print("Forecast Metrics:", metrics)
    
    # Classification Example
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Convert to DataFrame
    X_train = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
    X_test = pd.DataFrame(X_test, columns=[f'feature_{i}' for i in range(20)])
    
    # Train classifier
    classifier = ChurnClassifier(n_estimators=100, max_depth=6, random_state=42)
    classifier.train(X_train, y_train)
    
    # Evaluate
    metrics = classifier.evaluate(X_test, y_test)
    print("\nClassifier Metrics:", {k: v for k, v in metrics.items() if k not in ['classification_report', 'confusion_matrix']})
    
    # Feature importance
    print("\nTop 5 Important Features:")
    print(classifier.get_feature_importance().head())
