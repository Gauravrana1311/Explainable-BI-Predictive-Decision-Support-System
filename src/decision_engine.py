"""
AI-powered decision support and recommendation engine
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionEngine:
    """Rule-based and ML-driven decision support system"""
    
    def __init__(self):
        self.rules = {}
        self.thresholds = {}
        
    def set_inventory_rules(self, 
                           min_stock_level: float = 0.2,
                           max_stock_level: float = 0.9,
                           reorder_point: float = 0.3):
        """
        Configure inventory management rules
        
        Args:
            min_stock_level: Minimum acceptable stock level (as fraction)
            max_stock_level: Maximum acceptable stock level
            reorder_point: Stock level to trigger reorder
        """
        self.rules['inventory'] = {
            'min_stock': min_stock_level,
            'max_stock': max_stock_level,
            'reorder_point': reorder_point
        }
        
    def inventory_recommendations(self, 
                                 current_stock: pd.DataFrame,
                                 predicted_demand: pd.DataFrame) -> pd.DataFrame:
        """
        Generate inventory optimization recommendations
        
        Args:
            current_stock: DataFrame with current inventory levels
            predicted_demand: DataFrame with demand forecasts
            
        Returns:
            DataFrame with recommendations
        """
        recommendations = []
        
        for idx, row in current_stock.iterrows():
            product = row['product']
            current = row['current_stock']
            capacity = row['capacity']
            
            # Get predicted demand
            demand = predicted_demand[predicted_demand['product'] == product]['predicted_demand'].values[0]
            
            # Calculate metrics
            stock_ratio = current / capacity
            days_of_stock = current / demand if demand > 0 else float('inf')
            
            # Generate recommendation
            if stock_ratio < self.rules['inventory']['reorder_point']:
                action = "URGENT_REORDER"
                quantity = int(capacity * 0.7 - current)
                priority = "HIGH"
                reason = f"Stock below reorder point ({stock_ratio:.1%}). Only {days_of_stock:.1f} days remaining."
                
            elif stock_ratio < self.rules['inventory']['min_stock']:
                action = "REORDER"
                quantity = int(capacity * 0.6 - current)
                priority = "MEDIUM"
                reason = f"Stock below minimum level ({stock_ratio:.1%})"
                
            elif stock_ratio > self.rules['inventory']['max_stock']:
                action = "REDUCE"
                quantity = int(current - capacity * 0.7)
                priority = "LOW"
                reason = f"Overstock detected ({stock_ratio:.1%}). Consider promotion."
                
            else:
                action = "MAINTAIN"
                quantity = 0
                priority = "LOW"
                reason = f"Stock level optimal ({stock_ratio:.1%})"
                
            recommendations.append({
                'product': product,
                'current_stock': current,
                'predicted_demand': demand,
                'days_of_stock': days_of_stock,
                'action': action,
                'recommended_quantity': quantity,
                'priority': priority,
                'reason': reason
            })
            
        return pd.DataFrame(recommendations)
        
    def customer_retention_strategy(self,
                                   customer_data: pd.DataFrame,
                                   churn_probability: pd.DataFrame) -> pd.DataFrame:
        """
        Generate customer retention recommendations
        
        Args:
            customer_data: DataFrame with customer information
            churn_probability: DataFrame with churn predictions
            
        Returns:
            DataFrame with retention strategies
        """
        strategies = []
        
        for idx, row in customer_data.iterrows():
            customer_id = row['customer_id']
            churn_prob = churn_probability[churn_probability['customer_id'] == customer_id]['churn_probability'].values[0]
            lifetime_value = row.get('lifetime_value', 0)
            last_purchase_days = row.get('days_since_last_purchase', 0)
            
            # Determine strategy based on churn risk and value
            if churn_prob > 0.7:
                if lifetime_value > 10000:
                    strategy = "VIP_INTERVENTION"
                    action = "Personal outreach from account manager + 20% discount on next purchase"
                    priority = "CRITICAL"
                else:
                    strategy = "STANDARD_RETENTION"
                    action = "Send personalized email with 15% discount code"
                    priority = "HIGH"
                    
            elif churn_prob > 0.5:
                strategy = "ENGAGEMENT_CAMPAIGN"
                action = "Send product recommendations based on purchase history"
                priority = "MEDIUM"
                
            elif churn_prob > 0.3:
                strategy = "MONITOR"
                action = "Include in regular newsletter with special offers"
                priority = "LOW"
                
            else:
                strategy = "MAINTAIN"
                action = "Continue standard communication"
                priority = "LOW"
                
            strategies.append({
                'customer_id': customer_id,
                'churn_probability': churn_prob,
                'lifetime_value': lifetime_value,
                'days_since_purchase': last_purchase_days,
                'strategy': strategy,
                'action': action,
                'priority': priority,
                'estimated_impact': lifetime_value * churn_prob  # Expected value saved
            })
            
        return pd.DataFrame(strategies).sort_values('estimated_impact', ascending=False)
        
    def pricing_optimization(self,
                           product_data: pd.DataFrame,
                           demand_elasticity: Dict[str, float]) -> pd.DataFrame:
        """
        Generate pricing recommendations
        
        Args:
            product_data: DataFrame with product information
            demand_elasticity: Dictionary of price elasticity by product
            
        Returns:
            DataFrame with pricing recommendations
        """
        recommendations = []
        
        for idx, row in product_data.iterrows():
            product = row['product']
            current_price = row['current_price']
            cost = row['cost']
            current_sales = row['monthly_sales']
            elasticity = demand_elasticity.get(product, -1.5)
            
            # Calculate current profit
            current_profit = (current_price - cost) * current_sales
            
            # Simulate price changes
            price_changes = [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]
            best_profit = current_profit
            best_price = current_price
            best_sales = current_sales
            
            for change in price_changes:
                new_price = current_price * (1 + change)
                # Expected sales change based on elasticity
                expected_sales = current_sales * (1 + elasticity * change)
                expected_profit = (new_price - cost) * expected_sales
                
                if expected_profit > best_profit:
                    best_profit = expected_profit
                    best_price = new_price
                    best_sales = expected_sales
                    
            # Generate recommendation
            if best_price > current_price:
                action = "INCREASE_PRICE"
                reason = f"Price elasticity allows {((best_price/current_price - 1) * 100):.1f}% increase"
            elif best_price < current_price:
                action = "DECREASE_PRICE"
                reason = f"Lower price will drive {((best_sales/current_sales - 1) * 100):.1f}% more volume"
            else:
                action = "MAINTAIN_PRICE"
                reason = "Current price is optimal"
                
            recommendations.append({
                'product': product,
                'current_price': current_price,
                'recommended_price': best_price,
                'price_change_pct': (best_price / current_price - 1) * 100,
                'current_monthly_profit': current_profit,
                'projected_monthly_profit': best_profit,
                'profit_increase': best_profit - current_profit,
                'action': action,
                'reason': reason
            })
            
        return pd.DataFrame(recommendations).sort_values('profit_increase', ascending=False)


class ScenarioSimulator:
    """What-if scenario simulation engine"""
    
    def __init__(self, base_data: pd.DataFrame, models: Dict):
        """
        Initialize simulator
        
        Args:
            base_data: Baseline data
            models: Dictionary of trained models
        """
        self.base_data = base_data.copy()
        self.models = models
        self.scenarios = {}
        
    def simulate_price_change(self,
                             price_change_pct: float,
                             demand_elasticity: float = -1.5) -> Dict:
        """
        Simulate impact of price changes
        
        Args:
            price_change_pct: Price change percentage (e.g., 10 for 10% increase)
            demand_elasticity: Price elasticity of demand
            
        Returns:
            Dictionary with simulation results
        """
        # Calculate impact on demand
        demand_change_pct = demand_elasticity * (price_change_pct / 100)
        
        # Baseline metrics
        baseline_price = self.base_data['price'].mean()
        baseline_demand = self.base_data['demand'].sum()
        baseline_revenue = self.base_data['revenue'].sum()
        
        # Simulated metrics
        new_price = baseline_price * (1 + price_change_pct / 100)
        new_demand = baseline_demand * (1 + demand_change_pct)
        new_revenue = new_price * new_demand
        
        results = {
            'scenario': 'price_change',
            'price_change_pct': price_change_pct,
            'baseline_price': baseline_price,
            'new_price': new_price,
            'baseline_demand': baseline_demand,
            'new_demand': new_demand,
            'demand_change_pct': demand_change_pct * 100,
            'baseline_revenue': baseline_revenue,
            'new_revenue': new_revenue,
            'revenue_change': new_revenue - baseline_revenue,
            'revenue_change_pct': (new_revenue / baseline_revenue - 1) * 100
        }
        
        self.scenarios['price_change'] = results
        return results
        
    def simulate_demand_shock(self,
                             demand_change_pct: float) -> Dict:
        """
        Simulate impact of demand changes
        
        Args:
            demand_change_pct: Demand change percentage
            
        Returns:
            Dictionary with simulation results
        """
        baseline_demand = self.base_data['demand'].sum()
        baseline_revenue = self.base_data['revenue'].sum()
        
        new_demand = baseline_demand * (1 + demand_change_pct / 100)
        new_revenue = baseline_revenue * (1 + demand_change_pct / 100)
        
        results = {
            'scenario': 'demand_shock',
            'demand_change_pct': demand_change_pct,
            'baseline_demand': baseline_demand,
            'new_demand': new_demand,
            'baseline_revenue': baseline_revenue,
            'new_revenue': new_revenue,
            'revenue_change': new_revenue - baseline_revenue
        }
        
        self.scenarios['demand_shock'] = results
        return results
        
    def compare_scenarios(self) -> pd.DataFrame:
        """
        Compare all simulated scenarios
        
        Returns:
            DataFrame comparing scenarios
        """
        if not self.scenarios:
            logger.warning("No scenarios to compare")
            return pd.DataFrame()
            
        comparison = []
        for name, results in self.scenarios.items():
            comparison.append({
                'scenario': name,
                'revenue_impact': results.get('revenue_change', 0),
                'revenue_change_pct': results.get('revenue_change_pct', 0)
            })
            
        return pd.DataFrame(comparison).sort_values('revenue_impact', ascending=False)


# Example usage
if __name__ == "__main__":
    # Decision Engine Example
    engine = DecisionEngine()
    engine.set_inventory_rules()
    
    # Sample inventory data
    inventory = pd.DataFrame({
        'product': ['Product_A', 'Product_B', 'Product_C'],
        'current_stock': [50, 800, 200],
        'capacity': [1000, 1000, 1000]
    })
    
    demand = pd.DataFrame({
        'product': ['Product_A', 'Product_B', 'Product_C'],
        'predicted_demand': [100, 50, 80]
    })
    
    recommendations = engine.inventory_recommendations(inventory, demand)
    print("Inventory Recommendations:")
    print(recommendations)
    
    # Scenario Simulation Example
    base_data = pd.DataFrame({
        'price': [100] * 30,
        'demand': np.random.normal(1000, 100, 30),
        'revenue': [100000] * 30
    })
    
    simulator = ScenarioSimulator(base_data, {})
    
    # Simulate 10% price increase
    results = simulator.simulate_price_change(price_change_pct=10)
    print("\nPrice Change Simulation:")
    print(f"Revenue Impact: ${results['revenue_change']:,.2f} ({results['revenue_change_pct']:.2f}%)")
