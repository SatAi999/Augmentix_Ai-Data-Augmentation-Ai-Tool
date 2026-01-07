"""
Time Series Augmenter Module

Augmentation for time-series and temporal data.
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Tuple


class TimeSeriesAugmenter:
    """
    Time-series aware augmentation.
    
    Methods:
    - Window slicing
    - Jittering (time and magnitude)
    - Scaling
    - Time warping
    - Trend-preserving interpolation
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize time series augmenter.
        
        Args:
            random_state: Random seed
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def augment_jitter(
        self,
        series: pd.Series,
        sigma: float = 0.03
    ) -> pd.Series:
        """
        Add random jitter to values.
        
        Args:
            series: Time series data
            sigma: Noise level (as fraction of std)
            
        Returns:
            Jittered series
        """
        noise = np.random.normal(0, series.std() * sigma, size=len(series))
        return series + noise
    
    def augment_scaling(
        self,
        series: pd.Series,
        sigma: float = 0.1
    ) -> pd.Series:
        """
        Random scaling.
        
        Args:
            series: Time series data
            sigma: Scaling variance
            
        Returns:
            Scaled series
        """
        scale_factor = np.random.normal(1.0, sigma)
        return series * scale_factor
    
    def augment_magnitude_warping(
        self,
        series: pd.Series,
        n_knots: int = 4,
        sigma: float = 0.2
    ) -> pd.Series:
        """
        Magnitude warping using smooth curves.
        
        Args:
            series: Time series
            n_knots: Number of warping knots
            sigma: Warping strength
            
        Returns:
            Warped series
        """
        # Generate random warping curve
        knots = np.linspace(0, len(series)-1, n_knots)
        warp_values = np.random.normal(1.0, sigma, n_knots)
        
        # Interpolate
        warp_curve = np.interp(np.arange(len(series)), knots, warp_values)
        
        return series * warp_curve
    
    def augment_window_slice(
        self,
        series: pd.Series,
        window_size: Optional[int] = None
    ) -> pd.Series:
        """
        Extract random window.
        
        Args:
            series: Time series
            window_size: Window size (None for random)
            
        Returns:
            Window slice
        """
        if window_size is None:
            window_size = int(len(series) * np.random.uniform(0.7, 1.0))
        
        if window_size >= len(series):
            return series.copy()
        
        start_idx = np.random.randint(0, len(series) - window_size + 1)
        return series.iloc[start_idx:start_idx+window_size].reset_index(drop=True)
    
    def augment_time_warp(
        self,
        series: pd.Series,
        n_knots: int = 4,
        sigma: float = 0.2
    ) -> pd.Series:
        """
        Time warping (stretch/compress time axis).
        
        Args:
            series: Time series
            n_knots: Number of warping knots
            sigma: Warping strength
            
        Returns:
            Time-warped series
        """
        original_indices = np.arange(len(series))
        
        # Generate warping knots
        knots = np.linspace(0, len(series)-1, n_knots)
        warp_values = knots + np.random.normal(0, len(series) * sigma, n_knots)
        warp_values = np.clip(warp_values, 0, len(series)-1)
        warp_values = np.sort(warp_values)  # Ensure monotonic
        
        # Interpolate warped time axis
        warped_indices = np.interp(original_indices, warp_values, knots)
        
        # Resample series at warped indices
        warped_series = np.interp(warped_indices, original_indices, series.values)
        
        return pd.Series(warped_series, index=series.index)
    
    def augment_trend_preserving(
        self,
        series: pd.Series,
        n_samples: int
    ) -> List[pd.Series]:
        """
        Generate samples preserving trend.
        
        Args:
            series: Original time series
            n_samples: Number of augmented series
            
        Returns:
            List of augmented series
        """
        augmented = []
        
        for _ in range(n_samples):
            # Randomly choose augmentation
            aug_type = np.random.choice(['jitter', 'scaling', 'magnitude_warp'])
            
            if aug_type == 'jitter':
                aug_series = self.augment_jitter(series)
            elif aug_type == 'scaling':
                aug_series = self.augment_scaling(series)
            else:
                aug_series = self.augment_magnitude_warping(series)
            
            augmented.append(aug_series)
        
        return augmented


if __name__ == "__main__":
    # Test time series augmenter
    print("=== TIME SERIES AUGMENTER TEST ===\n")
    
    # Create test time series
    np.random.seed(42)
    t = np.linspace(0, 10, 100)
    series = pd.Series(np.sin(t) + np.random.normal(0, 0.1, 100))
    
    augmenter = TimeSeriesAugmenter(random_state=42)
    
    # Test augmentations
    jittered = augmenter.augment_jitter(series)
    scaled = augmenter.augment_scaling(series)
    warped = augmenter.augment_magnitude_warping(series)
    
    print(f"Original: mean={series.mean():.3f}, std={series.std():.3f}")
    print(f"Jittered: mean={jittered.mean():.3f}, std={jittered.std():.3f}")
    print(f"Scaled: mean={scaled.mean():.3f}, std={scaled.std():.3f}")
    print(f"Warped: mean={warped.mean():.3f}, std={warped.std():.3f}")
