"""
Data ingestion from CSV files and REST APIs with validation
"""
import pandas as pd
import numpy as np
import requests
from pathlib import Path
from typing import Optional, Dict, List
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataIngestion:
    """Handles data ingestion from multiple sources"""
    
    def __init__(self):
        self.validation_report = {}
        
    def load_csv(self, file_path: Path, **kwargs) -> pd.DataFrame:
        """
        Load data from CSV file with error handling
        
        Args:
            file_path: Path to CSV file
            **kwargs: Additional arguments for pd.read_csv
            
        Returns:
            DataFrame with loaded data
        """
        try:
            df = pd.read_csv(file_path, **kwargs)
            logger.info(f"Loaded {len(df)} rows from {file_path}")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
            
    def load_from_api(self, endpoint: str, params: Optional[Dict] = None,
                     headers: Optional[Dict] = None) -> pd.DataFrame:
        """
        Load data from REST API
        
        Args:
            endpoint: API endpoint URL
            params: Query parameters
            headers: Request headers
            
        Returns:
            DataFrame with API response data
        """
        try:
            response = requests.get(endpoint, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Convert to DataFrame
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                df = pd.json_normalize(data)
            else:
                raise ValueError("Unexpected API response format")
                
            logger.info(f"Loaded {len(df)} rows from API")
            return df
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request error: {e}")
            raise
            
    def validate_schema(self, df: pd.DataFrame, 
                       expected_columns: List[str]) -> bool:
        """
        Validate DataFrame schema against expected columns
        
        Args:
            df: DataFrame to validate
            expected_columns: List of expected column names
            
        Returns:
            True if schema is valid
        """
        missing_cols = set(expected_columns) - set(df.columns)
        extra_cols = set(df.columns) - set(expected_columns)
        
        if missing_cols:
            logger.warning(f"Missing columns: {missing_cols}")
            self.validation_report['missing_columns'] = list(missing_cols)
            return False
            
        if extra_cols:
            logger.info(f"Extra columns found: {extra_cols}")
            self.validation_report['extra_columns'] = list(extra_cols)
            
        return True
        
    def validate_data_quality(self, df: pd.DataFrame) -> Dict:
        """
        Perform comprehensive data quality checks
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with validation metrics
        """
        report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'data_types': df.dtypes.astype(str).to_dict()
        }
        
        # Check for negative values in numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        negative_counts = {}
        for col in numeric_cols:
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                negative_counts[col] = neg_count
                
        if negative_counts:
            report['negative_values'] = negative_counts
            
        self.validation_report.update(report)
        logger.info(f"Data quality report generated: {report['total_rows']} rows, "
                   f"{report['duplicate_rows']} duplicates")
        
        return report
        
    def detect_outliers(self, df: pd.DataFrame, 
                       columns: Optional[List[str]] = None,
                       method: str = 'iqr') -> Dict:
        """
        Detect outliers using IQR or Z-score method
        
        Args:
            df: DataFrame to analyze
            columns: Columns to check (None = all numeric columns)
            method: 'iqr' or 'zscore'
            
        Returns:
            Dictionary with outlier counts per column
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
            
        outliers = {}
        
        for col in columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outlier_mask = (df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outlier_mask = z_scores > 3
                
            outliers[col] = outlier_mask.sum()
            
        logger.info(f"Outlier detection completed using {method} method")
        return outliers
        
    def generate_data_profile(self, df: pd.DataFrame) -> Dict:
        """
        Generate comprehensive data profile
        
        Args:
            df: DataFrame to profile
            
        Returns:
            Dictionary with profiling information
        """
        profile = {
            'shape': df.shape,
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
            'numeric_summary': df.describe().to_dict(),
            'column_types': df.dtypes.value_counts().to_dict()
        }
        
        # Date columns detection
        date_cols = []
        for col in df.columns:
            try:
                pd.to_datetime(df[col])
                date_cols.append(col)
            except:
                continue
                
        if date_cols:
            profile['potential_date_columns'] = date_cols
            
        return profile


# Example usage
if __name__ == "__main__":
    from config import RAW_DATA_DIR
    
    ingestion = DataIngestion()
    
    # Create sample data for testing
    sample_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=100),
        'sales': np.random.normal(1000, 200, 100),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 100),
        'quantity': np.random.randint(10, 100, 100)
    })
    
    sample_file = RAW_DATA_DIR / 'sample_sales.csv'
    sample_data.to_csv(sample_file, index=False)
    
    # Load and validate
    df = ingestion.load_csv(sample_file)
    quality_report = ingestion.validate_data_quality(df)
    print("Quality Report:", quality_report)
    
    outliers = ingestion.detect_outliers(df, columns=['sales', 'quantity'])
    print("Outliers:", outliers)
