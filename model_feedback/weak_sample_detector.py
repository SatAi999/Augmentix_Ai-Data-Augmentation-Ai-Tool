"""
Weak Sample Detector Module

Identifies samples where model performs poorly.
Guides augmentation to improve model in weak regions.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error


class WeakSampleDetector:
    """
    Detects samples where model has low confidence or makes errors.
    
    Uses a baseline model to identify:
    - Misclassified samples
    - Low confidence predictions
    - Decision boundary regions
    - Hard-to-learn patterns
    """
    
    def __init__(
        self,
        task_type: str = 'classification',
        random_state: Optional[int] = None
    ):
        """
        Initialize weak sample detector.
        
        Args:
            task_type: 'classification' or 'regression'
            random_state: Random seed
        """
        self.task_type = task_type
        self.random_state = random_state
        
        # Initialize baseline model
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
        
        self.is_fitted = False
        self.weak_samples = None
        self.confidence_scores = None
    
    def fit_and_detect(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        confidence_threshold: float = 0.6
    ) -> Dict[str, Any]:
        """
        Fit model and detect weak samples.
        
        Args:
            X: Features
            y: Target
            confidence_threshold: Threshold for weak samples
            
        Returns:
            Detection results
        """
        # Fit model
        self.model.fit(X, y)
        self.is_fitted = True
        
        # Get predictions and confidence
        if self.task_type == 'classification':
            predictions = self.model.predict(X)
            probabilities = self.model.predict_proba(X)
            
            # Confidence is max probability
            confidence = np.max(probabilities, axis=1)
            
            # Identify weak samples
            errors = predictions != y
            low_confidence = confidence < confidence_threshold
            
            weak_mask = errors | low_confidence
            
            # Metrics
            accuracy = accuracy_score(y, predictions)
            f1 = f1_score(y, predictions, average='weighted')
            
            results = {
                'accuracy': accuracy,
                'f1_score': f1,
                'n_errors': int(errors.sum()),
                'n_low_confidence': int(low_confidence.sum()),
                'n_weak_samples': int(weak_mask.sum()),
                'weak_sample_indices': np.where(weak_mask)[0].tolist(),
                'confidence_scores': confidence.tolist(),
                'predictions': predictions.tolist()
            }
        
        else:  # regression
            predictions = self.model.predict(X)
            
            # For regression, use residuals as "confidence" proxy
            residuals = np.abs(y - predictions)
            residual_threshold = np.percentile(residuals, 75)  # Top 25% errors
            
            weak_mask = residuals > residual_threshold
            
            # Metrics
            mse = mean_squared_error(y, predictions)
            rmse = np.sqrt(mse)
            
            results = {
                'mse': mse,
                'rmse': rmse,
                'n_weak_samples': int(weak_mask.sum()),
                'weak_sample_indices': np.where(weak_mask)[0].tolist(),
                'residuals': residuals.tolist(),
                'predictions': predictions.tolist()
            }
        
        self.weak_samples = weak_mask
        self.confidence_scores = confidence if self.task_type == 'classification' else residuals
        
        return results
    
    def get_weak_regions(
        self,
        X: pd.DataFrame,
        n_clusters: int = 5
    ) -> Dict[int, List[int]]:
        """
        Identify weak regions in feature space.
        
        Args:
            X: Features
            n_clusters: Number of regions to identify
            
        Returns:
            Dictionary mapping cluster to weak sample indices
        """
        from sklearn.cluster import KMeans
        
        if not self.is_fitted or self.weak_samples is None:
            raise ValueError("Must call fit_and_detect first")
        
        # Get weak samples
        weak_X = X[self.weak_samples]
        
        if len(weak_X) < n_clusters:
            return {0: np.where(self.weak_samples)[0].tolist()}
        
        # Cluster weak samples
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state)
        clusters = kmeans.fit_predict(weak_X)
        
        # Group by cluster
        weak_indices = np.where(self.weak_samples)[0]
        regions = {}
        
        for cluster_id in range(n_clusters):
            cluster_mask = clusters == cluster_id
            regions[cluster_id] = weak_indices[cluster_mask].tolist()
        
        return regions
    
    def suggest_augmentation_targets(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        top_k: int = 100
    ) -> pd.DataFrame:
        """
        Suggest which samples to augment around.
        
        Args:
            X: Features
            y: Target
            top_k: Number of targets to return
            
        Returns:
            Dataframe of augmentation targets
        """
        if not self.is_fitted or self.confidence_scores is None:
            self.fit_and_detect(X, y)
        
        # Get indices of weakest samples
        if self.task_type == 'classification':
            # Lowest confidence
            weak_indices = np.argsort(self.confidence_scores)[:top_k]
        else:
            # Highest residuals
            weak_indices = np.argsort(-self.confidence_scores)[:top_k]
        
        # Return dataframe
        targets = X.iloc[weak_indices].copy()
        targets['target'] = y.iloc[weak_indices].values
        
        if self.task_type == 'classification':
            targets['confidence'] = self.confidence_scores[weak_indices]
        else:
            targets['residual'] = self.confidence_scores[weak_indices]
        
        return targets
    
    def compute_feature_importance(self) -> pd.Series:
        """
        Get feature importance from trained model.
        
        Returns:
            Feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        importance = self.model.feature_importances_
        feature_names = self.model.feature_names_in_
        
        return pd.Series(importance, index=feature_names).sort_values(ascending=False)


if __name__ == "__main__":
    # Test weak sample detector
    print("=== WEAK SAMPLE DETECTOR TEST ===\n")
    
    from sklearn.datasets import make_classification
    
    # Create test dataset with some noise
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        flip_y=0.1,  # Add label noise
        random_state=42
    )
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y, name='target')
    
    # Detect weak samples
    detector = WeakSampleDetector(task_type='classification', random_state=42)
    results = detector.fit_and_detect(X_df, y_series, confidence_threshold=0.7)
    
    print(f"Model Accuracy: {results['accuracy']:.3f}")
    print(f"F1 Score: {results['f1_score']:.3f}")
    print(f"Errors: {results['n_errors']}")
    print(f"Low Confidence: {results['n_low_confidence']}")
    print(f"Total Weak Samples: {results['n_weak_samples']}")
    print()
    
    # Get augmentation targets
    targets = detector.suggest_augmentation_targets(X_df, y_series, top_k=10)
    print(f"Top {len(targets)} augmentation targets identified")
    print("\nFeature Importance:")
    print(detector.compute_feature_importance().head())
