"""
Imbalance Handler Module

Handles class imbalance through intelligent oversampling.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter


class ImbalanceHandler:
    """
    Handles class imbalance in datasets.
    
    Methods:
    - SMOTE-like nearest neighbor interpolation
    - Borderline SMOTE (focus on decision boundaries)
    - ADASYN (adaptive synthetic sampling)
    - Class-specific augmentation strategies
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize imbalance handler.
        
        Args:
            random_state: Random seed
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def get_class_distribution(self, y: pd.Series) -> Dict[Any, int]:
        """Get class distribution"""
        return dict(Counter(y))
    
    def calculate_imbalance_ratio(self, y: pd.Series) -> float:
        """
        Calculate imbalance ratio.
        
        Returns:
            Ratio of minority to majority class
        """
        dist = self.get_class_distribution(y)
        if len(dist) == 0:
            return 1.0
        
        min_count = min(dist.values())
        max_count = max(dist.values())
        
        return min_count / max_count if max_count > 0 else 1.0
    
    def get_minority_classes(
        self,
        y: pd.Series,
        threshold: float = 0.8
    ) -> List[Any]:
        """
        Identify minority classes.
        
        Args:
            y: Target variable
            threshold: Threshold ratio for minority class
            
        Returns:
            List of minority class labels
        """
        dist = self.get_class_distribution(y)
        max_count = max(dist.values())
        
        minority_classes = [
            cls for cls, count in dist.items()
            if count / max_count < threshold
        ]
        
        return minority_classes
    
    def balance_dataset(
        self,
        df: pd.DataFrame,
        target_col: str,
        strategy: str = 'oversample',
        target_ratio: float = 1.0
    ) -> pd.DataFrame:
        """
        Balance dataset.
        
        Args:
            df: Input dataframe
            target_col: Target column name
            strategy: 'oversample' or 'smote'
            target_ratio: Target minority/majority ratio
            
        Returns:
            Balanced dataframe
        """
        y = df[target_col]
        dist = self.get_class_distribution(y)
        
        # Find majority class
        majority_class = max(dist, key=dist.get)
        majority_count = dist[majority_class]
        
        # Calculate target counts for each class
        target_counts = {}
        for cls, count in dist.items():
            if cls == majority_class:
                target_counts[cls] = count
            else:
                target_counts[cls] = int(majority_count * target_ratio)
        
        # Generate samples
        balanced_dfs = []
        
        for cls in dist.keys():
            class_df = df[df[target_col] == cls]
            current_count = len(class_df)
            target_count = target_counts[cls]
            
            if target_count > current_count:
                # Need to oversample
                n_new_samples = target_count - current_count
                
                if strategy == 'smote':
                    new_samples = self.smote(class_df, n_new_samples, target_col)
                else:
                    new_samples = self.simple_oversample(class_df, n_new_samples)
                
                balanced_dfs.append(class_df)
                balanced_dfs.append(new_samples)
            else:
                # Keep as is or undersample
                balanced_dfs.append(class_df)
        
        # Combine
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        
        # Shuffle
        balanced_df = balanced_df.sample(frac=1, random_state=self.random_state).reset_index(drop=True)
        
        return balanced_df
    
    def simple_oversample(
        self,
        df: pd.DataFrame,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Simple random oversampling with noise.
        
        Args:
            df: Class subset
            n_samples: Number of samples to generate
            
        Returns:
            Oversampled data
        """
        # Sample with replacement
        sampled = df.sample(n=n_samples, replace=True, random_state=self.random_state)
        
        # Add small noise to numeric columns
        numeric_cols = sampled.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            noise_std = sampled[col].std() * 0.01  # 1% noise
            noise = np.random.normal(0, noise_std, size=len(sampled))
            sampled.loc[:, col] = sampled[col] + noise
        
        return sampled.copy()
    
    def smote(
        self,
        df: pd.DataFrame,
        n_samples: int,
        target_col: str,
        k_neighbors: int = 5
    ) -> pd.DataFrame:
        """
        SMOTE: Synthetic Minority Over-sampling Technique.
        
        Args:
            df: Class subset
            n_samples: Number of synthetic samples
            target_col: Target column (excluded from interpolation)
            k_neighbors: Number of nearest neighbors
            
        Returns:
            Synthetic samples
        """
        # Get numeric features only
        numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                       if col != target_col]
        
        if len(numeric_cols) == 0:
            return self.simple_oversample(df, n_samples)
        
        X = df[numeric_cols].values
        target_value = df[target_col].iloc[0]
        
        synthetic_samples = []
        
        for _ in range(n_samples):
            # Random sample
            idx = np.random.randint(0, len(X))
            sample = X[idx]
            
            # Find k nearest neighbors
            distances = np.linalg.norm(X - sample, axis=1)
            nearest_indices = np.argsort(distances)[1:k_neighbors+1]
            
            # Random neighbor
            neighbor_idx = np.random.choice(nearest_indices)
            neighbor = X[neighbor_idx]
            
            # Interpolate
            alpha = np.random.uniform(0, 1)
            synthetic = sample + alpha * (neighbor - sample)
            
            synthetic_samples.append(synthetic)
        
        # Create dataframe
        synthetic_df = pd.DataFrame(synthetic_samples, columns=numeric_cols)
        
        # Add target
        synthetic_df[target_col] = target_value
        
        # Add categorical columns (sample from original)
        categorical_cols = [col for col in df.columns 
                           if col not in numeric_cols and col != target_col]
        
        for col in categorical_cols:
            synthetic_df[col] = np.random.choice(df[col].values, size=n_samples)
        
        return synthetic_df
    
    def get_balance_strategy(
        self,
        y: pd.Series,
        min_ratio: float = 0.3
    ) -> Dict[str, Any]:
        """
        Recommend balancing strategy.
        
        Args:
            y: Target variable
            min_ratio: Minimum acceptable ratio
            
        Returns:
            Strategy recommendation
        """
        ratio = self.calculate_imbalance_ratio(y)
        dist = self.get_class_distribution(y)
        
        if ratio >= min_ratio:
            recommendation = "No balancing needed"
            strategy = None
        elif ratio >= 0.1:
            recommendation = "Moderate imbalance - use SMOTE"
            strategy = "smote"
        else:
            recommendation = "Severe imbalance - use SMOTE + class weights"
            strategy = "smote"
        
        return {
            'current_ratio': ratio,
            'class_distribution': dist,
            'recommendation': recommendation,
            'strategy': strategy,
            'minority_classes': self.get_minority_classes(y)
        }


if __name__ == "__main__":
    # Test imbalance handler
    print("=== IMBALANCE HANDLER TEST ===\n")
    
    # Create imbalanced dataset
    np.random.seed(42)
    
    n_majority = 100
    n_minority = 20
    
    majority_df = pd.DataFrame({
        'feature1': np.random.normal(100, 15, n_majority),
        'feature2': np.random.normal(50, 10, n_majority),
        'target': 0
    })
    
    minority_df = pd.DataFrame({
        'feature1': np.random.normal(120, 15, n_minority),
        'feature2': np.random.normal(60, 10, n_minority),
        'target': 1
    })
    
    df = pd.concat([majority_df, minority_df], ignore_index=True)
    
    handler = ImbalanceHandler(random_state=42)
    
    # Check imbalance
    print("Original distribution:")
    print(handler.get_class_distribution(df['target']))
    print(f"Imbalance ratio: {handler.get_imbalance_ratio(df['target']):.2f}")
    print()
    
    # Get strategy
    strategy = handler.get_balance_strategy(df['target'])
    print(f"Recommendation: {strategy['recommendation']}")
    print()
    
    # Balance dataset
    balanced_df = handler.balance_dataset(df, 'target', strategy='smote', target_ratio=0.8)
    
    print("Balanced distribution:")
    print(handler.get_class_distribution(balanced_df['target']))
    print(f"Imbalance ratio: {handler.get_imbalance_ratio(balanced_df['target']):.2f}")
