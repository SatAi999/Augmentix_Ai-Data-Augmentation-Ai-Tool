"""
Performance Validator Module

Validates that augmentation improves model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score


class PerformanceValidator:
    """
    Validates model performance before and after augmentation.
    
    Ensures augmentation improves (or at least doesn't degrade) model quality.
    """
    
    def __init__(
        self,
        task_type: str = 'classification',
        random_state: Optional[int] = None
    ):
        """
        Initialize validator.
        
        Args:
            task_type: 'classification' or 'regression'
            random_state: Random seed
        """
        self.task_type = task_type
        self.random_state = random_state
        
        # Create baseline model
        if task_type == 'classification':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                max_depth=10
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=100,
                random_state=random_state,
                max_depth=10
            )
    
    def evaluate_baseline(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate baseline performance.
        
        Args:
            X: Features
            y: Target
            cv: Cross-validation folds
            
        Returns:
            Performance metrics
        """
        if self.task_type == 'classification':
            # Accuracy
            accuracy_scores = cross_val_score(
                self.model, X, y,
                cv=cv,
                scoring='accuracy'
            )
            
            # F1
            f1_scores = cross_val_score(
                self.model, X, y,
                cv=cv,
                scoring='f1_weighted'
            )
            
            metrics = {
                'accuracy_mean': float(np.mean(accuracy_scores)),
                'accuracy_std': float(np.std(accuracy_scores)),
                'f1_mean': float(np.mean(f1_scores)),
                'f1_std': float(np.std(f1_scores))
            }
        
        else:  # regression
            # R2
            r2_scores = cross_val_score(
                self.model, X, y,
                cv=cv,
                scoring='r2'
            )
            
            # RMSE
            mse_scores = -cross_val_score(
                self.model, X, y,
                cv=cv,
                scoring='neg_mean_squared_error'
            )
            rmse_scores = np.sqrt(mse_scores)
            
            metrics = {
                'r2_mean': float(np.mean(r2_scores)),
                'r2_std': float(np.std(r2_scores)),
                'rmse_mean': float(np.mean(rmse_scores)),
                'rmse_std': float(np.std(rmse_scores))
            }
        
        return metrics
    
    def compare_performance(
        self,
        X_original: pd.DataFrame,
        y_original: pd.Series,
        X_augmented: pd.DataFrame,
        y_augmented: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Compare performance before and after augmentation.
        
        Args:
            X_original: Original training features
            y_original: Original training target
            X_augmented: Augmented training features
            y_augmented: Augmented training target
            X_test: Test features
            y_test: Test target
            
        Returns:
            Performance comparison
        """
        # Train on original
        self.model.fit(X_original, y_original)
        
        if self.task_type == 'classification':
            y_pred_original = self.model.predict(X_test)
            original_accuracy = accuracy_score(y_test, y_pred_original)
            original_f1 = f1_score(y_test, y_pred_original, average='weighted')
            
            original_metrics = {
                'accuracy': original_accuracy,
                'f1_score': original_f1
            }
        else:
            y_pred_original = self.model.predict(X_test)
            original_r2 = r2_score(y_test, y_pred_original)
            original_rmse = np.sqrt(mean_squared_error(y_test, y_pred_original))
            
            original_metrics = {
                'r2': original_r2,
                'rmse': original_rmse
            }
        
        # Train on augmented
        self.model.fit(X_augmented, y_augmented)
        
        if self.task_type == 'classification':
            y_pred_augmented = self.model.predict(X_test)
            augmented_accuracy = accuracy_score(y_test, y_pred_augmented)
            augmented_f1 = f1_score(y_test, y_pred_augmented, average='weighted')
            
            augmented_metrics = {
                'accuracy': augmented_accuracy,
                'f1_score': augmented_f1
            }
            
            # Improvement
            improvement = {
                'accuracy_delta': augmented_accuracy - original_accuracy,
                'f1_delta': augmented_f1 - original_f1,
                'improved': augmented_f1 > original_f1
            }
        else:
            y_pred_augmented = self.model.predict(X_test)
            augmented_r2 = r2_score(y_test, y_pred_augmented)
            augmented_rmse = np.sqrt(mean_squared_error(y_test, y_pred_augmented))
            
            augmented_metrics = {
                'r2': augmented_r2,
                'rmse': augmented_rmse
            }
            
            # Improvement
            improvement = {
                'r2_delta': augmented_r2 - original_r2,
                'rmse_delta': original_rmse - augmented_rmse,  # Lower is better
                'improved': augmented_r2 > original_r2
            }
        
        return {
            'original': original_metrics,
            'augmented': augmented_metrics,
            'improvement': improvement
        }
    
    def validate_augmentation(
        self,
        performance_comparison: Dict[str, Any],
        min_improvement: float = 0.0
    ) -> Dict[str, Any]:
        """
        Validate if augmentation is beneficial.
        
        Args:
            performance_comparison: Result from compare_performance
            min_improvement: Minimum required improvement
            
        Returns:
            Validation decision
        """
        improvement = performance_comparison['improvement']
        
        if self.task_type == 'classification':
            delta = improvement['f1_delta']
        else:
            delta = improvement['r2_delta']
        
        is_valid = delta >= min_improvement
        
        if is_valid:
            verdict = "SAFE"
            message = "Augmentation improves model performance"
        elif delta >= -0.01:  # Small degradation acceptable
            verdict = "WARNING"
            message = "Augmentation has minimal impact"
        else:
            verdict = "REJECT"
            message = "Augmentation degrades model performance"
        
        return {
            'verdict': verdict,
            'message': message,
            'improvement_delta': float(delta),
            'is_valid': is_valid
        }


if __name__ == "__main__":
    # Test performance validator
    print("=== PERFORMANCE VALIDATOR TEST ===\n")
    
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Create dataset
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        n_classes=2,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    X_train_df = pd.DataFrame(X_train, columns=[f'f{i}' for i in range(10)])
    y_train_series = pd.Series(y_train)
    X_test_df = pd.DataFrame(X_test, columns=[f'f{i}' for i in range(10)])
    y_test_series = pd.Series(y_test)
    
    # Simulate augmentation (add noise)
    X_aug = np.vstack([X_train, X_train + np.random.normal(0, 0.1, X_train.shape)])
    y_aug = np.concatenate([y_train, y_train])
    
    X_aug_df = pd.DataFrame(X_aug, columns=[f'f{i}' for i in range(10)])
    y_aug_series = pd.Series(y_aug)
    
    validator = PerformanceValidator(task_type='classification', random_state=42)
    
    # Compare performance
    comparison = validator.compare_performance(
        X_train_df, y_train_series,
        X_aug_df, y_aug_series,
        X_test_df, y_test_series
    )
    
    print("Original performance:", comparison['original'])
    print("Augmented performance:", comparison['augmented'])
    print("Improvement:", comparison['improvement'])
    
    # Validate
    validation = validator.validate_augmentation(comparison)
    print(f"\nVerdict: {validation['verdict']}")
    print(f"Message: {validation['message']}")
