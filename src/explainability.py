"""
SHAP-based explainable AI implementation [web:1][web:5][web:8]
"""
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from typing import Optional, List, Dict, Any
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP-based model explainability [web:5][web:8]"""
    
    def __init__(self, model: Any, model_type: str = 'tree'):
        """
        Initialize SHAP explainer
        
        Args:
            model: Trained ML model
            model_type: 'tree', 'linear', 'kernel', or 'deep'
        """
        self.model = model
        self.model_type = model_type
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        
    def create_explainer(self, X_background: Optional[pd.DataFrame] = None):
        """
        Create appropriate SHAP explainer based on model type
        
        Args:
            X_background: Background dataset for KernelExplainer
        """
        try:
            if self.model_type == 'tree':
                # For tree-based models (XGBoost, Random Forest, etc.)
                self.explainer = shap.TreeExplainer(self.model)
                logger.info("TreeExplainer created")
                
            elif self.model_type == 'linear':
                # For linear models
                self.explainer = shap.LinearExplainer(self.model, X_background)
                logger.info("LinearExplainer created")
                
            elif self.model_type == 'kernel':
                # Model-agnostic explainer
                self.explainer = shap.KernelExplainer(
                    self.model.predict, 
                    X_background
                )
                logger.info("KernelExplainer created")
                
            elif self.model_type == 'deep':
                # For deep learning models
                self.explainer = shap.DeepExplainer(self.model, X_background)
                logger.info("DeepExplainer created")
                
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
                
        except Exception as e:
            logger.error(f"Error creating explainer: {e}")
            raise
            
    def compute_shap_values(self, X: pd.DataFrame):
        """
        Compute SHAP values for given data
        
        Args:
            X: Input features DataFrame
        """
        if self.explainer is None:
            raise ValueError("Explainer not initialized. Call create_explainer() first.")
            
        try:
            self.shap_values = self.explainer.shap_values(X)
            
            # Get expected value (base value)
            if hasattr(self.explainer, 'expected_value'):
                self.expected_value = self.explainer.expected_value
            
            logger.info(f"SHAP values computed for {len(X)} instances")
            
        except Exception as e:
            logger.error(f"Error computing SHAP values: {e}")
            raise
            
    def get_feature_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Get global feature importance using mean absolute SHAP values
        
        Args:
            X: Input features DataFrame
            
        Returns:
            DataFrame with feature importance scores
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
            
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values = np.abs(self.shap_values[0]).mean(axis=0)
        else:
            shap_values = np.abs(self.shap_values).mean(axis=0)
            
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': shap_values
        }).sort_values('importance', ascending=False)
        
        return importance_df
        
    def plot_summary(self, X: pd.DataFrame, plot_type: str = 'dot',
                    max_display: int = 20, show: bool = True):
        """
        Create SHAP summary plot (global explanation)
        
        Args:
            X: Input features DataFrame
            plot_type: 'dot', 'bar', 'violin'
            max_display: Maximum number of features to display
            show: Whether to display the plot
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
            
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values, 
            X, 
            plot_type=plot_type,
            max_display=max_display,
            show=False
        )
        plt.tight_layout()
        
        if show:
            plt.show()
            
        return plt.gcf()
        
    def plot_waterfall(self, X: pd.DataFrame, instance_index: int,
                      show: bool = True):
        """
        Create waterfall plot for a single prediction (local explanation)
        
        Args:
            X: Input features DataFrame
            instance_index: Index of instance to explain
            show: Whether to display the plot
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
            
        # Handle multi-class case (use first class)
        if isinstance(self.shap_values, list):
            shap_values = self.shap_values[0][instance_index]
            expected_value = self.expected_value[0]
        else:
            shap_values = self.shap_values[instance_index]
            expected_value = self.expected_value
            
        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values,
                base_values=expected_value,
                data=X.iloc[instance_index].values,
                feature_names=X.columns.tolist()
            ),
            show=False
        )
        
        if show:
            plt.show()
            
        return plt.gcf()
        
    def plot_force(self, X: pd.DataFrame, instance_index: int,
                  matplotlib: bool = True):
        """
        Create force plot for a single prediction
        
        Args:
            X: Input features DataFrame
            instance_index: Index of instance to explain
            matplotlib: Use matplotlib (True) or JavaScript visualization (False)
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
            
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values = self.shap_values[0][instance_index]
            expected_value = self.expected_value[0]
        else:
            shap_values = self.shap_values[instance_index]
            expected_value = self.expected_value
            
        if matplotlib:
            return shap.force_plot(
                expected_value,
                shap_values,
                X.iloc[instance_index],
                matplotlib=True,
                show=False
            )
        else:
            return shap.force_plot(
                expected_value,
                shap_values,
                X.iloc[instance_index]
            )
            
    def plot_dependence(self, X: pd.DataFrame, feature: str,
                       interaction_feature: Optional[str] = 'auto',
                       show: bool = True):
        """
        Create dependence plot showing feature interaction
        
        Args:
            X: Input features DataFrame
            feature: Feature name to analyze
            interaction_feature: Feature to color by ('auto' for automatic selection)
            show: Whether to display the plot
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
            
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values = self.shap_values[0]
        else:
            shap_values = self.shap_values
            
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature,
            shap_values,
            X,
            interaction_index=interaction_feature,
            show=False
        )
        
        if show:
            plt.show()
            
        return plt.gcf()
        
    def explain_prediction(self, X: pd.DataFrame, instance_index: int,
                          top_n: int = 10) -> Dict:
        """
        Generate comprehensive explanation for a single prediction
        
        Args:
            X: Input features DataFrame
            instance_index: Index of instance to explain
            top_n: Number of top features to include
            
        Returns:
            Dictionary with explanation details
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
            
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values = self.shap_values[0][instance_index]
            expected_value = self.expected_value[0]
        else:
            shap_values = self.shap_values[instance_index]
            expected_value = self.expected_value
            
        # Create explanation DataFrame
        explanation_df = pd.DataFrame({
            'feature': X.columns,
            'feature_value': X.iloc[instance_index].values,
            'shap_value': shap_values
        })
        
        # Sort by absolute SHAP value
        explanation_df['abs_shap'] = np.abs(explanation_df['shap_value'])
        explanation_df = explanation_df.sort_values('abs_shap', ascending=False)
        
        # Get top features
        top_features = explanation_df.head(top_n)
        
        explanation = {
            'instance_index': instance_index,
            'base_value': expected_value,
            'prediction': expected_value + shap_values.sum(),
            'top_features': top_features.to_dict('records'),
            'positive_impact': explanation_df[explanation_df['shap_value'] > 0]['shap_value'].sum(),
            'negative_impact': explanation_df[explanation_df['shap_value'] < 0]['shap_value'].sum()
        }
        
        return explanation
        
    def generate_text_explanation(self, X: pd.DataFrame, instance_index: int,
                                 top_n: int = 5) -> str:
        """
        Generate human-readable text explanation
        
        Args:
            X: Input features DataFrame
            instance_index: Index of instance to explain
            top_n: Number of top features to include
            
        Returns:
            Text explanation string
        """
        explanation = self.explain_prediction(X, instance_index, top_n)
        
        text = f"Prediction Explanation (Instance {instance_index}):\n"
        text += f"Base Value: {explanation['base_value']:.4f}\n"
        text += f"Final Prediction: {explanation['prediction']:.4f}\n\n"
        text += f"Top {top_n} Contributing Features:\n"
        
        for i, feature in enumerate(explanation['top_features'], 1):
            impact = "increases" if feature['shap_value'] > 0 else "decreases"
            text += f"{i}. {feature['feature']} = {feature['feature_value']:.4f} "
            text += f"({impact} prediction by {abs(feature['shap_value']):.4f})\n"
            
        return text
        
    def save_explanations(self, X: pd.DataFrame, output_dir: Path):
        """
        Save all explanation visualizations
        
        Args:
            X: Input features DataFrame
            output_dir: Directory to save plots
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Summary plot
        fig = self.plot_summary(X, show=False)
        fig.savefig(output_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature importance
        importance_df = self.get_feature_importance(X)
        importance_df.to_csv(output_dir / 'feature_importance.csv', index=False)
        
        logger.info(f"Explanations saved to {output_dir}")


# Example usage
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    
    # Generate sample data
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # Convert to DataFrame
    feature_names = [f'feature_{i}' for i in range(20)]
    X_train = pd.DataFrame(X_train, columns=feature_names)
    X_test = pd.DataFrame(X_test, columns=feature_names)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Create SHAP explainer
    explainer = SHAPExplainer(model, model_type='tree')
    explainer.create_explainer()
    
    # Compute SHAP values
    explainer.compute_shap_values(X_test[:100])
    
    # Get feature importance
    importance = explainer.get_feature_importance(X_test[:100])
    print("Top 5 Important Features:")
    print(importance.head())
    
    # Generate explanation for single instance
    text_explanation = explainer.generate_text_explanation(X_test[:100], instance_index=0)
    print("\n" + text_explanation)
    
    # Create visualizations
    explainer.plot_summary(X_test[:100])
