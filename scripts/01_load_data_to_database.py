"""
Complete data pipeline: CSV → Validation → SQLite
RUN THIS AFTER generate_sample_data.py
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.database_manager import DatabaseManager
from config import (
    RAW_DATA_DIR, DATABASE_PATH,
    SALES_SCHEMA, CUSTOMER_SCHEMA, PRODUCT_SCHEMA
)
import pandas as pd

print("\n" + "="*70)
print("📦 LOADING DATA INTO DATABASE")
print("="*70 + "\n")

# Initialize database
db = DatabaseManager(DATABASE_PATH)

# Create tables
print("1️⃣ Creating database tables...")
db.create_table('sales_data', SALES_SCHEMA)
db.create_table('customers', CUSTOMER_SCHEMA)
db.create_table('products', PRODUCT_SCHEMA)
print("   ✅ Tables created\n")

# Load CSVs
print("2️⃣ Loading CSV files...")
sales_df = pd.read_csv(RAW_DATA_DIR / 'sales_data.csv')
customers_df = pd.read_csv(RAW_DATA_DIR / 'customers_data.csv')
products_df = pd.read_csv(RAW_DATA_DIR / 'products_data.csv')
print(f"   ✅ Loaded {len(sales_df):,} sales records")
print(f"   ✅ Loaded {len(customers_df):,} customer records")
print(f"   ✅ Loaded {len(products_df):,} product records\n")

# Insert into database
print("3️⃣ Inserting data into database...")
db.insert_dataframe(sales_df, 'sales_data', if_exists='replace')
db.insert_dataframe(customers_df, 'customers', if_exists='replace')
db.insert_dataframe(products_df, 'products', if_exists='replace')
print("   ✅ All data inserted\n")

# Verify
print("4️⃣ Verification:")
for table in ['sales_data', 'customers', 'products']:
    count = db.get_row_count(table)
    print(f"   📊 {table}: {count:,} rows")

db.close()

print("\n" + "="*70)
print("✅ DATA PIPELINE COMPLETE!")
print(f"💾 Database location: {DATABASE_PATH}")
print("="*70 + "\n")
