"""
Synthetic Generator Module

Advanced synthetic data generation using statistical models.
Simplified implementation (CTGAN-inspired without deep learning).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from scipy import stats


class SyntheticGenerator:
    """
    Generate synthetic tabular data using statistical methods.
    
    Uses Gaussian Copula approach:
    1. Transform each column to uniform [0,1]
    2. Transform to standard normal
    3. Estimate correlation in normal space
    4. Sample from multivariate normal
    5. Inverse transform back to original distributions
    """
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize synthetic generator.
        
        Args:
            random_state: Random seed
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
        
        self.fitted = False
        self.numeric_columns = []
        self.categorical_columns = []
        self.column_distributions = {}
        self.correlation_matrix = None
    
    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit generator to data.
        
        Args:
            df: Training data
        """
        self.numeric_columns = list(df.select_dtypes(include=[np.number]).columns)
        self.categorical_columns = list(df.select_dtypes(exclude=[np.number]).columns)
        
        # Fit distributions for numeric columns
        for col in self.numeric_columns:
            self.column_distributions[col] = self._fit_column_distribution(df[col])
        
        # Store categorical distributions
        for col in self.categorical_columns:
            value_counts = df[col].value_counts(normalize=True)
            self.column_distributions[col] = {
                'type': 'categorical',
                'probabilities': value_counts.to_dict(),
                'categories': list(value_counts.index)
            }
        
        # Compute correlation in transformed space
        if len(self.numeric_columns) > 1:
            # Transform to uniform
            uniform_data = np.zeros((len(df), len(self.numeric_columns)))
            
            for i, col in enumerate(self.numeric_columns):
                uniform_data[:, i] = self._transform_to_uniform(
                    df[col].values,
                    self.column_distributions[col]
                )
            
            # Transform to normal
            normal_data = stats.norm.ppf(np.clip(uniform_data, 0.001, 0.999))
            
            # Compute correlation
            self.correlation_matrix = np.corrcoef(normal_data.T)
        else:
            self.correlation_matrix = np.array([[1.0]])
        
        self.fitted = True
    
    def generate(self, n_samples: int) -> pd.DataFrame:
        """
        Generate synthetic samples.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Synthetic dataframe
        """
        if not self.fitted:
            raise ValueError("Generator must be fitted before generating samples")
        
        synthetic_data = {}
        
        # Generate numeric columns
        if len(self.numeric_columns) > 0:
            # Sample from multivariate normal
            mean = np.zeros(len(self.numeric_columns))
            
            try:
                normal_samples = np.random.multivariate_normal(
                    mean=mean,
                    cov=self.correlation_matrix,
                    size=n_samples
                )
            except np.linalg.LinAlgError:
                # Fallback to independent sampling
                normal_samples = np.random.normal(
                    loc=0,
                    scale=1,
                    size=(n_samples, len(self.numeric_columns))
                )
            
            # Transform to uniform
            uniform_samples = stats.norm.cdf(normal_samples)
            
            # Inverse transform to original distributions
            for i, col in enumerate(self.numeric_columns):
                synthetic_data[col] = self._inverse_transform_from_uniform(
                    uniform_samples[:, i],
                    self.column_distributions[col]
                )
        
        # Generate categorical columns
        for col in self.categorical_columns:
            dist = self.column_distributions[col]
            categories = dist['categories']
            probs = [dist['probabilities'][cat] for cat in categories]
            
            synthetic_data[col] = np.random.choice(
                categories,
                size=n_samples,
                p=probs
            )
        
        return pd.DataFrame(synthetic_data)
    
    def _fit_column_distribution(self, series: pd.Series) -> Dict[str, Any]:
        """Fit distribution to a numeric column"""
        clean_data = series.dropna().values
        
        # Fit normal distribution (simple approach)
        mean = np.mean(clean_data)
        std = np.std(clean_data)
        
        return {
            'type': 'normal',
            'mean': mean,
            'std': std,
            'min': np.min(clean_data),
            'max': np.max(clean_data)
        }
    
    def _transform_to_uniform(
        self,
        data: np.ndarray,
        distribution: Dict[str, Any]
    ) -> np.ndarray:
        """Transform data to uniform [0, 1]"""
        if distribution['type'] == 'normal':
            # Use CDF of fitted normal
            uniform = stats.norm.cdf(
                data,
                loc=distribution['mean'],
                scale=distribution['std']
            )
        else:
            # Empirical CDF
            sorted_data = np.sort(data)
            ranks = np.searchsorted(sorted_data, data)
            uniform = ranks / len(data)
        
        return uniform
    
    def _inverse_transform_from_uniform(
        self,
        uniform_data: np.ndarray,
        distribution: Dict[str, Any]
    ) -> np.ndarray:
        """Inverse transform from uniform to original distribution"""
        if distribution['type'] == 'normal':
            # Use inverse CDF (PPF) of normal
            samples = stats.norm.ppf(
                uniform_data,
                loc=distribution['mean'],
                scale=distribution['std']
            )
            
            # Clip to observed range
            samples = np.clip(
                samples,
                distribution['min'],
                distribution['max']
            )
        else:
            # Use quantiles
            samples = np.quantile(uniform_data, uniform_data)
        
        return samples
    
    def generate_conditional(
        self,
        n_samples: int,
        conditions: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Generate samples conditional on specified values.
        
        Args:
            n_samples: Number of samples
            conditions: Dictionary of {column: value} conditions
            
        Returns:
            Conditional synthetic samples
        """
        # Generate unconditional samples (simplified)
        # Full implementation would condition the copula
        
        synthetic = self.generate(n_samples * 2)
        
        # Filter to match conditions
        mask = pd.Series([True] * len(synthetic))
        
        for col, value in conditions.items():
            if col in synthetic.columns:
                mask &= (synthetic[col] == value)
        
        # Take first n_samples matching conditions
        filtered = synthetic[mask].head(n_samples)
        
        # If not enough, relax and fill with forced values
        if len(filtered) < n_samples:
            additional = self.generate(n_samples - len(filtered))
            for col, value in conditions.items():
                if col in additional.columns:
                    additional[col] = value
            filtered = pd.concat([filtered, additional], ignore_index=True)
        
        return filtered.head(n_samples)


if __name__ == "__main__":
    # Test synthetic generator
    print("=== SYNTHETIC GENERATOR TEST ===\n")
    
    # Create test data
    np.random.seed(42)
    
    df = pd.DataFrame({
        'age': np.random.normal(40, 10, 100),
        'income': np.random.normal(60000, 15000, 100),
        'category': np.random.choice(['A', 'B', 'C'], 100)
    })
    
    generator = SyntheticGenerator(random_state=42)
    generator.fit(df)
    
    # Generate synthetic data
    synthetic = generator.generate(n_samples=50)
    
    print("Original statistics:")
    print(df.describe())
    print("\nSynthetic statistics:")
    print(synthetic.describe())
    print("\nCategory distribution:")
    print("Original:", df['category'].value_counts(normalize=True).to_dict())
    print("Synthetic:", synthetic['category'].value_counts(normalize=True).to_dict())
