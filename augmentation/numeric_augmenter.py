"""
Numeric Augmenter Module

Statistical augmentation for numeric features.
PURE STATISTICAL - NO LLM INVOLVEMENT.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from scipy import stats


@dataclass
class AugmentationConfig:
    """Configuration for numeric augmentation"""
    method: str  # 'gaussian_noise', 'kde', 'bootstrap', 'interpolation'
    intensity: float = 0.1  # Augmentation intensity (0-1)
    preserve_distribution: bool = True
    respect_correlations: bool = True
    random_state: Optional[int] = None


class NumericAugmenter:
    """
    Statistical augmentation for numeric features.
    
    Methods:
    - Gaussian noise addition (controlled by distribution stats)
    - Kernel Density Estimation (KDE) sampling
    - Bootstrap resampling
    - Linear interpolation between samples
    - Correlation-preserving augmentation
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize numeric augmenter.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def augment_gaussian_noise(
        self,
        series: pd.Series,
        n_samples: int,
        noise_level: float = 0.1
    ) -> np.ndarray:
        """
        Add Gaussian noise to existing samples.
        
        Args:
            series: Original data
            n_samples: Number of augmented samples
            noise_level: Noise standard deviation as fraction of data std
            
        Returns:
            Augmented samples
        """
        clean_data = series.dropna().values
        
        if len(clean_data) == 0:
            return np.array([])
        
        # Sample from original data
        indices = np.random.choice(len(clean_data), size=n_samples, replace=True)
        base_samples = clean_data[indices]
        
        # Add Gaussian noise
        noise_std = clean_data.std() * noise_level
        noise = np.random.normal(0, noise_std, size=n_samples)
        
        augmented = base_samples + noise
        
        # Clip to observed range
        augmented = np.clip(augmented, clean_data.min(), clean_data.max())
        
        return augmented
    
    def augment_kde(
        self,
        series: pd.Series,
        n_samples: int,
        bandwidth: Optional[float] = None
    ) -> np.ndarray:
        """
        Sample from Kernel Density Estimation.
        
        Args:
            series: Original data
            n_samples: Number of samples
            bandwidth: KDE bandwidth (None for automatic)
            
        Returns:
            Generated samples
        """
        clean_data = series.dropna().values
        
        if len(clean_data) < 2:
            return self.augment_gaussian_noise(series, n_samples)
        
        # Fit KDE
        if bandwidth is None:
            # Scott's rule
            bandwidth = clean_data.std() * (len(clean_data) ** (-1/5))
        
        kde = stats.gaussian_kde(clean_data, bw_method=bandwidth)
        
        # Sample from KDE
        samples = kde.resample(n_samples).flatten()
        
        # Clip to reasonable range (3 std from mean)
        mean, std = clean_data.mean(), clean_data.std()
        samples = np.clip(samples, mean - 3*std, mean + 3*std)
        
        return samples
    
    def augment_bootstrap(
        self,
        series: pd.Series,
        n_samples: int
    ) -> np.ndarray:
        """
        Bootstrap resampling with slight perturbation.
        
        Args:
            series: Original data
            n_samples: Number of samples
            
        Returns:
            Bootstrapped samples
        """
        clean_data = series.dropna().values
        
        # Bootstrap sample
        samples = np.random.choice(clean_data, size=n_samples, replace=True)
        
        # Add small jitter (1% of std)
        jitter = np.random.normal(0, clean_data.std() * 0.01, size=n_samples)
        samples = samples + jitter
        
        return samples
    
    def augment_interpolation(
        self,
        series: pd.Series,
        n_samples: int
    ) -> np.ndarray:
        """
        Linear interpolation between random pairs.
        
        Args:
            series: Original data
            n_samples: Number of samples
            
        Returns:
            Interpolated samples
        """
        clean_data = series.dropna().values
        
        if len(clean_data) < 2:
            return self.augment_bootstrap(series, n_samples)
        
        # Random pairs
        idx1 = np.random.choice(len(clean_data), size=n_samples)
        idx2 = np.random.choice(len(clean_data), size=n_samples)
        
        # Random interpolation weights
        alpha = np.random.uniform(0, 1, size=n_samples)
        
        # Interpolate
        samples = alpha * clean_data[idx1] + (1 - alpha) * clean_data[idx2]
        
        return samples
    
    def augment_column(
        self,
        series: pd.Series,
        n_samples: int,
        config: AugmentationConfig
    ) -> np.ndarray:
        """
        Augment a single column based on configuration.
        
        Args:
            series: Original data
            n_samples: Number of samples to generate
            config: Augmentation configuration
            
        Returns:
            Augmented samples
        """
        method_map = {
            'gaussian_noise': self.augment_gaussian_noise,
            'kde': self.augment_kde,
            'bootstrap': self.augment_bootstrap,
            'interpolation': self.augment_interpolation
        }
        
        method = method_map.get(config.method, self.augment_gaussian_noise)
        
        # Generate samples
        if config.method == 'gaussian_noise':
            samples = method(series, n_samples, noise_level=config.intensity)
        else:
            samples = method(series, n_samples)
        
        return samples
    
    def augment_correlated_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        n_samples: int,
        correlation_matrix: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """
        Augment correlated features while preserving correlations.
        
        Uses multivariate normal sampling based on empirical correlation.
        
        Args:
            df: Original dataframe
            columns: Columns to augment together
            n_samples: Number of samples
            correlation_matrix: Optional pre-computed correlation matrix
            
        Returns:
            Augmented samples for specified columns
        """
        # Extract data
        data = df[columns].dropna()
        
        if len(data) < 2:
            # Not enough data
            return pd.DataFrame(np.zeros((n_samples, len(columns))), columns=columns)
        
        # Compute statistics
        means = data.mean().values
        
        if correlation_matrix is None:
            correlation_matrix = data.corr().values
        
        stds = data.std().values
        
        # Covariance matrix
        cov_matrix = np.outer(stds, stds) * correlation_matrix
        
        # Sample from multivariate normal
        try:
            samples = np.random.multivariate_normal(
                mean=means,
                cov=cov_matrix,
                size=n_samples
            )
        except np.linalg.LinAlgError:
            # Fallback: independent sampling
            samples = np.zeros((n_samples, len(columns)))
            for i, col in enumerate(columns):
                samples[:, i] = self.augment_gaussian_noise(df[col], n_samples)
        
        return pd.DataFrame(samples, columns=columns)
    
    def augment_with_constraints(
        self,
        series: pd.Series,
        n_samples: int,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        config: Optional[AugmentationConfig] = None
    ) -> np.ndarray:
        """
        Augment with hard constraints.
        
        Args:
            series: Original data
            n_samples: Number of samples
            min_value: Minimum allowed value
            max_value: Maximum allowed value
            config: Augmentation configuration
            
        Returns:
            Constrained augmented samples
        """
        if config is None:
            config = AugmentationConfig(method='gaussian_noise')
        
        # Generate samples
        samples = self.augment_column(series, n_samples, config)
        
        # Apply constraints
        if min_value is not None:
            samples = np.maximum(samples, min_value)
        if max_value is not None:
            samples = np.minimum(samples, max_value)
        
        return samples


if __name__ == "__main__":
    # Test numeric augmenter
    print("=== NUMERIC AUGMENTER TEST ===\n")
    
    # Create test data
    np.random.seed(42)
    original_data = pd.Series(np.random.normal(100, 15, 100), name='test_feature')
    
    augmenter = NumericAugmenter(random_state=42)
    
    # Test different methods
    methods = ['gaussian_noise', 'kde', 'bootstrap', 'interpolation']
    
    for method in methods:
        config = AugmentationConfig(method=method, intensity=0.1)
        augmented = augmenter.augment_column(original_data, n_samples=50, config=config)
        
        print(f"{method}:")
        print(f"  Original mean: {original_data.mean():.2f}, std: {original_data.std():.2f}")
        print(f"  Augmented mean: {augmented.mean():.2f}, std: {augmented.std():.2f}")
        print()
    
    # Test correlated features
    df = pd.DataFrame({
        'feature1': np.random.normal(100, 15, 100),
        'feature2': np.random.normal(50, 10, 100)
    })
    df['feature2'] = df['feature2'] + 0.7 * df['feature1']  # Create correlation
    
    print("Correlated features:")
    print(f"Original correlation: {df.corr().iloc[0, 1]:.3f}")
    
    augmented_df = augmenter.augment_correlated_features(
        df, ['feature1', 'feature2'], n_samples=50
    )
    
    combined = pd.concat([df, augmented_df], ignore_index=True)
    print(f"Augmented correlation: {combined.corr().iloc[0, 1]:.3f}")
