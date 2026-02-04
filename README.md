## 📊 Explainable Business Intelligence & Predictive Decision Support System
```
A production-ready BI architecture integrating **Python ML**, **SHAP Explainability**, and **Streamlit** for comprehensive business analytics and AI-driven decision making.
```

### 🎯 Project Overview
```
This system bridges traditional Business Intelligence with modern Machine Learning by providing:
- **Predictive Analytics** (Python ML) - Sales forecasting and churn prediction
- **Explainable AI** (SHAP) - Transparent ML model interpretability
- **Prescriptive Analytics** (Decision Engine) - Actionable recommendations
- **What-If Analysis** (Streamlit) - Interactive scenario simulation
```

### 🎯 Problem Statement
```
Traditional Business Intelligence tools (Power BI, Tableau) excel at **historical reporting** but fail to answer critical business questions:

### ❌ What Traditional BI Cannot Do:
- **Predict the future** - Only shows what happened, not what will happen
- **Explain predictions** - AI models are "black boxes" without transparency
- **Provide actions** - Shows problems but not solutions
- **Test scenarios** - Cannot simulate "what if" decisions

### ✅ What This System Solves:

|         Business Challenge           |                      Solution                        |
|--------------------------------------|------------------------------------------------------|
| **"Which customers will churn?"**    | ML predicts individual churn risk with 85%+ accuracy |
| **"Why did the model predict this?"**| SHAP explains predictions transparently              |
| **"What should I do about it?"**     | Decision engine provides actionable recommendations  |
| **"What if we raise prices 10%?"**   | Interactive scenario simulation shows impact         |
| **"What will sales be next month?"** | Prophet forecasting with confidence intervals        |
```

### 🛠️ Technology Stack
```
|       Component      |          Technology            |
|----------------------|--------------------------------|
| **Data Storage**     | SQLite                         |
| **Data Processing**  | Pandas, NumPy                  |
| **Machine Learning** | Scikit-learn, XGBoost, Prophet |
| **Explainable AI**   | SHAP                           |
| **ML Dashboard**     | Streamlit, Plotly              |
| **Version Control**  | Git, GitHub                    |
```

### ⚡ Quick Start
```
### 1. Installation

# Clone repository
```git clone https://github.com/Gauravrana1311/Explainable-BI-Predictive-Decision-Support-System.git```
```cd Explainable Business Intelligence & Predictive Decision Support System```

# Create virtual environment
```python -m venv venv```

# Activate virtual environment
# Windows:
```venv\Scripts\activate```
# Mac/Linux:
```source venv/bin/activate```

# Install dependencies
```pip install -r requirements.txt```

### 2. Generate Sample Data

# Generate sample business data
```python scripts/generate_sample_data.py```

# Load data into SQLite database
```python scripts/01_load_data_to_database.py```

# Verify database
```python scripts/check_database.py```

### 3. Run Applications
```streamlit run streamlit_app/app.py```
```

### 📦 Sample Data
```
The system includes a data generator that creates:

36,000+ sales transactions over 2 years
500 customer profiles with realistic behavior patterns
8 products across 3 categories (Electronics, Furniture, Stationery)
Seasonal patterns and growth trends
```


### 👤 Author
```
Gaurav Singh Rana
GitHub -- https://github.com/Gauravrana1311 
LinkedIn -- www.linkedin.com/in/gaurav-singh-rana-a53269249
```