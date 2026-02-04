"""
Generate realistic sample business data for testing
Run this first before any other scripts
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import RAW_DATA_DIR

# Set random seed for reproducibility
np.random.seed(42)

print("🎲 Generating sample business data...")

# ==================== GENERATE SALES DATA ====================
print("\n1️⃣ Generating sales transactions...")

# Date range: 2 years of daily data
start_date = datetime(2023, 1, 1)
end_date = datetime(2024, 12, 31)
date_range = pd.date_range(start=start_date, end=end_date, freq='D')

# Products
products = [
    {'id': 'P001', 'name': 'Laptop Pro', 'category': 'Electronics', 'cost': 800, 'price': 1200},
    {'id': 'P002', 'name': 'Wireless Mouse', 'category': 'Electronics', 'cost': 15, 'price': 30},
    {'id': 'P003', 'name': 'Office Chair', 'category': 'Furniture', 'cost': 100, 'price': 200},
    {'id': 'P004', 'name': 'Desk Lamp', 'category': 'Furniture', 'cost': 20, 'price': 45},
    {'id': 'P005', 'name': 'Notebook Set', 'category': 'Stationery', 'cost': 5, 'price': 15},
    {'id': 'P006', 'name': 'USB Cable', 'category': 'Electronics', 'cost': 3, 'price': 10},
    {'id': 'P007', 'name': 'Monitor Stand', 'category': 'Furniture', 'cost': 30, 'price': 60},
    {'id': 'P008', 'name': 'Keyboard Pro', 'category': 'Electronics', 'cost': 50, 'price': 100}
]

regions = ['North', 'South', 'East', 'West']

# Generate transactions
transactions = []
transaction_id = 1

for date in date_range:
    # More sales on weekdays, less on weekends
    is_weekend = date.dayofweek >= 5
    daily_transactions = np.random.poisson(50 if not is_weekend else 30)
    
    # Seasonal effect (more sales in Nov-Dec)
    if date.month in [11, 12]:
        daily_transactions = int(daily_transactions * 1.5)
    
    for _ in range(daily_transactions):
        product = np.random.choice(products)
        quantity = np.random.randint(1, 5)
        
        # Add some price variation (discounts)
        price_variation = np.random.uniform(0.9, 1.1)
        unit_price = product['price'] * price_variation
        sales = quantity * unit_price
        
        transactions.append({
            'transaction_id': f'T{transaction_id:06d}',
            'date': date.strftime('%Y-%m-%d'),
            'product_id': product['id'],
            'product_name': product['name'],
            'category': product['category'],
            'quantity': quantity,
            'unit_price': round(unit_price, 2),
            'sales': round(sales, 2),
            'region': np.random.choice(regions),
            'customer_id': f'C{np.random.randint(1, 501):04d}'
        })
        transaction_id += 1

sales_df = pd.DataFrame(transactions)
print(f"   ✅ Generated {len(sales_df)} sales transactions")

# Save to CSV
sales_df.to_csv(RAW_DATA_DIR / 'sales_data.csv', index=False)
print(f"   💾 Saved to: {RAW_DATA_DIR / 'sales_data.csv'}")

# ==================== GENERATE CUSTOMER DATA ====================
print("\n2️⃣ Generating customer profiles...")

customers = []
for i in range(1, 501):
    tenure_months = np.random.randint(1, 60)
    total_purchases = np.random.randint(1, 50)
    avg_order_value = np.random.uniform(50, 500)
    lifetime_value = total_purchases * avg_order_value
    
    # Calculate churn probability based on features
    days_since_last = np.random.randint(1, 180)
    
    # Higher churn if: low tenure, low purchases, long time since last purchase
    churn_score = (
        (days_since_last / 180) * 0.4 +
        (1 - tenure_months / 60) * 0.3 +
        (1 - total_purchases / 50) * 0.3
    )
    churn_flag = 1 if churn_score > 0.6 else 0
    
    customers.append({
        'customer_id': f'C{i:04d}',
        'customer_name': f'Customer_{i}',
        'age': np.random.randint(18, 70),
        'gender': np.random.choice(['Male', 'Female']),
        'tenure_months': tenure_months,
        'total_purchases': total_purchases,
        'lifetime_value': round(lifetime_value, 2),
        'days_since_last_purchase': days_since_last,
        'churn_flag': churn_flag
    })

customers_df = pd.DataFrame(customers)
print(f"   ✅ Generated {len(customers_df)} customer profiles")
print(f"   📊 Churn rate: {customers_df['churn_flag'].mean():.1%}")

customers_df.to_csv(RAW_DATA_DIR / 'customers_data.csv', index=False)
print(f"   💾 Saved to: {RAW_DATA_DIR / 'customers_data.csv'}")

# ==================== GENERATE PRODUCT DATA ====================
print("\n3️⃣ Generating product inventory...")

products_data = []
for product in products:
    stock_quantity = np.random.randint(50, 500)
    reorder_level = int(stock_quantity * 0.3)
    
    products_data.append({
        'product_id': product['id'],
        'product_name': product['name'],
        'category': product['category'],
        'cost': product['cost'],
        'price': product['price'],
        'stock_quantity': stock_quantity,
        'reorder_level': reorder_level
    })

products_df = pd.DataFrame(products_data)
print(f"   ✅ Generated {len(products_df)} product records")

products_df.to_csv(RAW_DATA_DIR / 'products_data.csv', index=False)
print(f"   💾 Saved to: {RAW_DATA_DIR / 'products_data.csv'}")

# ==================== SUMMARY ====================
print("\n" + "="*60)
print("✅ DATA GENERATION COMPLETE!")
print("="*60)
print(f"📁 All files saved in: {RAW_DATA_DIR}")
print("\nGenerated files:")
print(f"  1. sales_data.csv - {len(sales_df):,} rows")
print(f"  2. customers_data.csv - {len(customers_df):,} rows")
print(f"  3. products_data.csv - {len(products_df):,} rows")
print("\n🚀 Ready for next step: Run data_ingestion.py")
print("="*60)
