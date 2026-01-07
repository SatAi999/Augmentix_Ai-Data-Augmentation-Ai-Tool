"""
Categorical Augmenter Module

Statistical augmentation for categorical features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from collections import Counter


class CategoricalAugmenter:
    """
    Statistical augmentation for categorical features.
    
    Methods:
    - Probability-based sampling
    - Balanced sampling
    - Conditional sampling (given other features)
    - Rare category augmentation
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize categorical augmenter.
        
        Args:
            random_state: Random seed
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def augment_probabilistic(
        self,
        series: pd.Series,
        n_samples: int
    ) -> np.ndarray:
        """
        Sample according to empirical probabilities.
        
        Args:
            series: Original categorical data
            n_samples: Number of samples
            
        Returns:
            Sampled categories
        """
        value_counts = series.value_counts(normalize=True)
        
        samples = np.random.choice(
            value_counts.index,
            size=n_samples,
            p=value_counts.values,
            replace=True
        )
        
        return samples
    
    def augment_balanced(
        self,
        series: pd.Series,
        n_samples: int
    ) -> np.ndarray:
        """
        Sample with balanced probabilities.
        
        Args:
            series: Original categorical data
            n_samples: Number of samples
            
        Returns:
            Balanced samples
        """
        unique_values = series.unique()
        
        # Equal probability for each category
        samples = np.random.choice(
            unique_values,
            size=n_samples,
            replace=True
        )
        
        return samples
    
    def augment_conditional(
        self,
        df: pd.DataFrame,
        target_col: str,
        condition_col: str,
        condition_value: Any,
        n_samples: int
    ) -> np.ndarray:
        """
        Sample conditionally on another feature.
        
        Args:
            df: Full dataframe
            target_col: Column to augment
            condition_col: Conditioning column
            condition_value: Value to condition on
            n_samples: Number of samples
            
        Returns:
            Conditional samples
        """
        # Filter by condition
        subset = df[df[condition_col] == condition_value][target_col]
        
        if len(subset) == 0:
            # Fallback to unconditional
            return self.augment_probabilistic(df[target_col], n_samples)
        
        # Sample from conditional distribution
        value_counts = subset.value_counts(normalize=True)
        
        samples = np.random.choice(
            value_counts.index,
            size=n_samples,
            p=value_counts.values,
            replace=True
        )
        
        return samples
    
    def augment_rare_categories(
        self,
        series: pd.Series,
        n_samples: int,
        rare_threshold: float = 0.05
    ) -> np.ndarray:
        """
        Oversample rare categories.
        
        Args:
            series: Original data
            n_samples: Number of samples
            rare_threshold: Threshold for rare category
            
        Returns:
            Samples with boosted rare categories
        """
        value_counts = series.value_counts(normalize=True)
        
        # Identify rare categories
        rare_categories = value_counts[value_counts < rare_threshold].index
        common_categories = value_counts[value_counts >= rare_threshold].index
        
        if len(rare_categories) == 0:
            return self.augment_probabilistic(series, n_samples)
        
        # Boost rare categories
        n_rare = int(n_samples * 0.3)  # 30% rare
        n_common = n_samples - n_rare
        
        # Sample rare
        rare_samples = np.random.choice(
            rare_categories,
            size=n_rare,
            replace=True
        )
        
        # Sample common
        common_probs = value_counts[common_categories]
        common_probs = common_probs / common_probs.sum()
        
        common_samples = np.random.choice(
            common_categories,
            size=n_common,
            p=common_probs.values,
            replace=True
        )
        
        # Combine
        samples = np.concatenate([rare_samples, common_samples])
        np.random.shuffle(samples)
        
        return samples
    
    def get_conditional_probabilities(
        self,
        df: pd.DataFrame,
        target_col: str,
        condition_col: str
    ) -> Dict[Any, Dict[Any, float]]:
        """
        Compute P(target | condition).
        
        Args:
            df: Input dataframe
            target_col: Target column
            condition_col: Conditioning column
            
        Returns:
            Nested dict of conditional probabilities
        """
        conditional_probs = {}
        
        for cond_value in df[condition_col].unique():
            subset = df[df[condition_col] == cond_value][target_col]
            probs = subset.value_counts(normalize=True).to_dict()
            conditional_probs[cond_value] = probs
        
        return conditional_probs


if __name__ == "__main__":
    # Test categorical augmenter
    print("=== CATEGORICAL AUGMENTER TEST ===\n")
    
    # Create test data
    categories = pd.Series(['A', 'A', 'A', 'B', 'B', 'C'], name='category')
    
    augmenter = CategoricalAugmenter(random_state=42)
    
    # Probabilistic sampling
    prob_samples = augmenter.augment_probabilistic(categories, n_samples=100)
    print("Probabilistic sampling:")
    print(pd.Series(prob_samples).value_counts(normalize=True))
    print()
    
    # Balanced sampling
    balanced_samples = augmenter.augment_balanced(categories, n_samples=100)
    print("Balanced sampling:")
    print(pd.Series(balanced_samples).value_counts(normalize=True))
    print()
    
    # Rare category augmentation
    rare_samples = augmenter.augment_rare_categories(categories, n_samples=100)
    print("Rare category augmentation:")
    print(pd.Series(rare_samples).value_counts(normalize=True))
