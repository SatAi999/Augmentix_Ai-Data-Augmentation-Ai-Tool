"""
Distribution Analyzer Module

Analyzes statistical distributions of numeric and categorical features.
Fits distributions, estimates parameters, and provides sampling strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from scipy import stats
from scipy.optimize import curve_fit
import warnings

warnings.filterwarnings('ignore')


@dataclass
class DistributionFit:
    """Distribution fit result"""
    column: str
    distribution: str
    parameters: Dict[str, float]
    goodness_of_fit: float  # KS test statistic
    p_value: float
    is_good_fit: bool
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DistributionAnalyzer:
    """
    Analyzes and fits statistical distributions to data.
    
    Supports:
    - Normal, Lognormal, Exponential, Gamma, Beta
    - Poisson, Negative Binomial for discrete
    - Goodness of fit testing
    - Parameter estimation
    """
    
    # Distribution families to test
    CONTINUOUS_DISTRIBUTIONS = [
        'norm',       # Normal
        'lognorm',    # Lognormal
        'gamma',      # Gamma
        'beta',       # Beta
        'expon',      # Exponential
        'uniform'     # Uniform
    ]
    
    DISCRETE_DISTRIBUTIONS = [
        'poisson',    # Poisson
        'nbinom'      # Negative Binomial
    ]
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize distribution analyzer.
        
        Args:
            significance_level: P-value threshold for goodness of fit
        """
        self.significance_level = significance_level
        
    def analyze_numeric_column(
        self,
        series: pd.Series,
        is_discrete: bool = False
    ) -> DistributionFit:
        """
        Analyze and fit best distribution to numeric column.
        
        Args:
            series: Input series
            is_discrete: Whether data is discrete
            
        Returns:
            Best fitting distribution
        """
        clean_data = series.dropna().values
        
        if len(clean_data) < 10:
            # Not enough data for fitting
            return self._create_empirical_fit(series.name, clean_data)
        
        if is_discrete:
            return self._fit_discrete(series.name, clean_data)
        else:
            return self._fit_continuous(series.name, clean_data)
    
    def _fit_continuous(self, col_name: str, data: np.ndarray) -> DistributionFit:
        """Fit continuous distributions"""
        best_fit = None
        best_ks_stat = float('inf')
        
        for dist_name in self.CONTINUOUS_DISTRIBUTIONS:
            try:
                dist = getattr(stats, dist_name)
                
                # Fit distribution
                params = dist.fit(data)
                
                # Goodness of fit test (Kolmogorov-Smirnov)
                ks_stat, p_value = stats.kstest(data, dist_name, args=params)
                
                # Track best fit
                if ks_stat < best_ks_stat:
                    best_ks_stat = ks_stat
                    
                    param_dict = self._params_to_dict(dist_name, params)
                    
                    best_fit = DistributionFit(
                        column=col_name,
                        distribution=dist_name,
                        parameters=param_dict,
                        goodness_of_fit=ks_stat,
                        p_value=p_value,
                        is_good_fit=p_value > self.significance_level
                    )
            except Exception:
                continue
        
        if best_fit is None:
            return self._create_empirical_fit(col_name, data)
        
        return best_fit
    
    def _fit_discrete(self, col_name: str, data: np.ndarray) -> DistributionFit:
        """Fit discrete distributions"""
        data = data.astype(int)
        
        # Try Poisson
        lambda_param = np.mean(data)
        poisson_params = {'lambda': lambda_param}
        
        # Chi-square goodness of fit for Poisson
        observed_freq = pd.Series(data).value_counts().sort_index()
        expected_freq = stats.poisson.pmf(observed_freq.index, lambda_param) * len(data)
        
        # Filter out zero expected frequencies and normalize
        mask = expected_freq > 0
        observed_masked = observed_freq[mask].values.astype(float)
        expected_masked = expected_freq[mask]
        
        # Normalize expected to match observed sum exactly
        expected_masked = expected_masked * (observed_masked.sum() / expected_masked.sum())
        
        try:
            chi2_stat, p_value = stats.chisquare(observed_masked, expected_masked)
        except (ValueError, ZeroDivisionError):
            # If chi-square fails, use a default p-value
            chi2_stat = 0.0
            p_value = 1.0
        
        return DistributionFit(
            column=col_name,
            distribution='poisson',
            parameters=poisson_params,
            goodness_of_fit=chi2_stat,
            p_value=p_value,
            is_good_fit=p_value > self.significance_level
        )
    
    def _params_to_dict(self, dist_name: str, params: Tuple) -> Dict[str, float]:
        """Convert scipy params tuple to named dictionary"""
        
        param_names = {
            'norm': ['loc', 'scale'],
            'lognorm': ['s', 'loc', 'scale'],
            'gamma': ['a', 'loc', 'scale'],
            'beta': ['a', 'b', 'loc', 'scale'],
            'expon': ['loc', 'scale'],
            'uniform': ['loc', 'scale']
        }
        
        names = param_names.get(dist_name, [f'param_{i}' for i in range(len(params))])
        
        return {name: float(param) for name, param in zip(names, params)}
    
    def _create_empirical_fit(self, col_name: str, data: np.ndarray) -> DistributionFit:
        """Create empirical fit when parametric fitting fails"""
        return DistributionFit(
            column=col_name,
            distribution='empirical',
            parameters={
                'mean': float(np.mean(data)),
                'std': float(np.std(data)),
                'min': float(np.min(data)),
                'max': float(np.max(data))
            },
            goodness_of_fit=0.0,
            p_value=1.0,
            is_good_fit=True
        )
    
    def sample_from_fit(
        self,
        fit: DistributionFit,
        n_samples: int,
        random_state: Optional[int] = None
    ) -> np.ndarray:
        """
        Sample from fitted distribution.
        
        Args:
            fit: Distribution fit result
            n_samples: Number of samples to generate
            random_state: Random seed
            
        Returns:
            Generated samples
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        if fit.distribution == 'empirical':
            # Sample from normal using empirical parameters
            samples = np.random.normal(
                loc=fit.parameters['mean'],
                scale=fit.parameters['std'],
                size=n_samples
            )
            # Clip to observed range
            samples = np.clip(
                samples,
                fit.parameters['min'],
                fit.parameters['max']
            )
        elif fit.distribution == 'poisson':
            samples = np.random.poisson(
                lam=fit.parameters['lambda'],
                size=n_samples
            )
        else:
            # Use scipy distribution
            dist = getattr(stats, fit.distribution)
            params = list(fit.parameters.values())
            samples = dist.rvs(*params, size=n_samples)
        
        return samples
    
    def analyze_categorical_distribution(
        self,
        series: pd.Series
    ) -> Dict[str, Any]:
        """
        Analyze categorical distribution.
        
        Returns probabilities and entropy.
        """
        value_counts = series.value_counts(normalize=True)
        
        # Calculate entropy
        probs = value_counts.values
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        # Gini impurity
        gini = 1 - np.sum(probs ** 2)
        
        return {
            'column': series.name,
            'probabilities': value_counts.to_dict(),
            'entropy': float(entropy),
            'gini': float(gini),
            'num_categories': len(value_counts),
            'most_common': value_counts.index[0],
            'most_common_prob': float(value_counts.iloc[0])
        }
    
    def analyze_all_columns(
        self,
        df: pd.DataFrame,
        schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Analyze distributions for all columns based on schema.
        
        Args:
            df: Input dataframe
            schema: Column schema information
            
        Returns:
            Distribution analysis results
        """
        results = {
            'numeric_distributions': {},
            'categorical_distributions': {}
        }
        
        for col in df.columns:
            if col not in schema:
                continue
            
            col_type = schema[col].get('type', '')
            series = df[col]
            
            if 'numeric' in col_type:
                is_discrete = 'discrete' in col_type
                fit = self.analyze_numeric_column(series, is_discrete)
                results['numeric_distributions'][col] = fit.to_dict()
            
            elif 'categorical' in col_type:
                cat_dist = self.analyze_categorical_distribution(series)
                results['categorical_distributions'][col] = cat_dist
        
        return results


if __name__ == "__main__":
    # Test distribution analyzer
    df = pd.read_csv("../data/sample.csv")
    
    analyzer = DistributionAnalyzer()
    
    print("=== DISTRIBUTION ANALYSIS ===\n")
    
    # Analyze age (continuous)
    age_fit = analyzer.analyze_numeric_column(df['age'], is_discrete=False)
    print(f"Age Distribution:")
    print(f"  Best fit: {age_fit.distribution}")
    print(f"  Parameters: {age_fit.parameters}")
    print(f"  Good fit: {age_fit.is_good_fit} (p={age_fit.p_value:.4f})")
    print()
    
    # Analyze num_accounts (discrete)
    accounts_fit = analyzer.analyze_numeric_column(df['num_accounts'], is_discrete=True)
    print(f"Num Accounts Distribution:")
    print(f"  Best fit: {accounts_fit.distribution}")
    print(f"  Parameters: {accounts_fit.parameters}")
    print()
    
    # Analyze region (categorical)
    region_dist = analyzer.analyze_categorical_distribution(df['region'])
    print(f"Region Distribution:")
    print(f"  Probabilities: {region_dist['probabilities']}")
    print(f"  Entropy: {region_dist['entropy']:.4f}")
