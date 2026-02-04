"""
SQLite Database Manager - Centralized data storage
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Manages all SQLite database operations
    This is your single source of truth for data
    """
    
    def __init__(self, db_path: Path):
        """
        Initialize database connection
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = None
        self.connect()
        
    def connect(self):
        """Establish database connection"""
        try:
            self.conn = sqlite3.connect(
                self.db_path,
                check_same_thread=False  # Allow multi-threaded access
            )
            logger.info(f"✅ Connected to database: {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"❌ Database connection error: {e}")
            raise
            
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("🔒 Database connection closed")
            
    def create_table(self, table_name: str, schema: Dict[str, str]):
        """
        Create a new table with specified schema
        
        Args:
            table_name: Name of the table
            schema: Dictionary of {column_name: data_type}
        
        Example:
            schema = {'id': 'INTEGER PRIMARY KEY', 'name': 'TEXT'}
        """
        columns = ", ".join([f"{col} {dtype}" for col, dtype in schema.items()])
        query = f"CREATE TABLE IF NOT EXISTS {table_name} ({columns})"
        
        try:
            cursor = self.conn.cursor()
            cursor.execute(query)
            self.conn.commit()
            logger.info(f"✅ Table '{table_name}' created/verified")
        except sqlite3.Error as e:
            logger.error(f"❌ Error creating table '{table_name}': {e}")
            raise
            
    def insert_dataframe(self, df: pd.DataFrame, table_name: str, 
                        if_exists: str = 'replace'):
        """
        Insert pandas DataFrame into database table
        
        Args:
            df: DataFrame to insert
            table_name: Target table name
            if_exists: 'replace', 'append', or 'fail'
        """
        try:
            df.to_sql(table_name, self.conn, if_exists=if_exists, index=False)
            logger.info(f"✅ Inserted {len(df):,} rows into '{table_name}'")
        except Exception as e:
            logger.error(f"❌ Error inserting data into '{table_name}': {e}")
            raise
            
    def query_to_dataframe(self, query: str) -> pd.DataFrame:
        """
        Execute SQL query and return results as DataFrame
        
        Args:
            query: SQL query string
            
        Returns:
            DataFrame with query results
        """
        try:
            df = pd.read_sql_query(query, self.conn)
            logger.info(f"✅ Query returned {len(df):,} rows")
            return df
        except Exception as e:
            logger.error(f"❌ Error executing query: {e}")
            raise
            
    def get_table_names(self) -> List[str]:
        """Get list of all tables in database"""
        query = "SELECT name FROM sqlite_master WHERE type='table'"
        df = self.query_to_dataframe(query)
        return df['name'].tolist()
        
    def get_table_info(self, table_name: str) -> pd.DataFrame:
        """Get schema information for a table"""
        query = f"PRAGMA table_info({table_name})"
        return self.query_to_dataframe(query)
        
    def get_row_count(self, table_name: str) -> int:
        """Get number of rows in a table"""
        query = f"SELECT COUNT(*) as count FROM {table_name}"
        result = self.query_to_dataframe(query)
        return result['count'].iloc[0]
        
    def export_table_to_csv(self, table_name: str, output_path: Path):
        """
        Export table to CSV for Power BI consumption
        
        Args:
            table_name: Table to export
            output_path: Where to save CSV file
        """
        query = f"SELECT * FROM {table_name}"
        df = self.query_to_dataframe(query)
        df.to_csv(output_path, index=False)
        logger.info(f"✅ Exported '{table_name}' to {output_path}")
        
    def execute_query(self, query: str):
        """Execute a SQL query without returning results"""
        try:
            cursor = self.conn.cursor()
            cursor.execute(query)
            self.conn.commit()
            logger.info("✅ Query executed successfully")
        except sqlite3.Error as e:
            logger.error(f"❌ Error executing query: {e}")
            raise
    
    def get_summary_stats(self, table_name: str) -> Dict:
        """Get summary statistics for a table"""
        row_count = self.get_row_count(table_name)
        info_df = self.get_table_info(table_name)
        
        return {
            'table_name': table_name,
            'total_rows': row_count,
            'total_columns': len(info_df),
            'columns': info_df['name'].tolist()
        }


# ==================== TESTING CODE ====================
if __name__ == "__main__":
    """
    Test the database manager
    Run this file directly to test: python src/database_manager.py
    """
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from config import DATABASE_PATH
    
    print("\n" + "="*60)
    print("🧪 TESTING DATABASE MANAGER")
    print("="*60 + "\n")
    
    # Create database manager
    db = DatabaseManager(DATABASE_PATH)
    
    # Create a test table
    test_schema = {
        'id': 'INTEGER PRIMARY KEY',
        'name': 'TEXT',
        'value': 'REAL'
    }
    db.create_table('test_table', test_schema)
    
    # Insert test data
    test_df = pd.DataFrame({
        'id': [1, 2, 3],
        'name': ['Alice', 'Bob', 'Charlie'],
        'value': [100.5, 200.7, 300.2]
    })
    db.insert_dataframe(test_df, 'test_table')
    
    # Query data back
    result = db.query_to_dataframe("SELECT * FROM test_table")
    print("\n📊 Test Data Retrieved:")
    print(result)
    
    # Get table info
    print("\n📋 Table Information:")
    info = db.get_table_info('test_table')
    print(info)
    
    # Get all tables
    print("\n📚 All Tables in Database:")
    tables = db.get_table_names()
    for table in tables:
        print(f"  - {table}")
    
    db.close()
    
    print("\n" + "="*60)
    print("✅ DATABASE MANAGER TEST COMPLETE!")
    print("="*60 + "\n")
