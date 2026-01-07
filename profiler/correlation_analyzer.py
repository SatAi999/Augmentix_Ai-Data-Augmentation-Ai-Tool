"""
Correlation Analyzer Module

Detects and quantifies relationships between features.
Critical for preserving dependencies during augmentation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from scipy import stats
from scipy.stats import chi2_contingency
import warnings

warnings.filterwarnings('ignore')


@dataclass
class CorrelationPair:
    """Correlation between two features"""
    feature1: str
    feature2: str
    correlation_type: str  # pearson, spearman, cramers_v
    correlation: float
    p_value: float
    is_significant: bool
    strength: str  # weak, moderate, strong
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CorrelationAnalyzer:
    """
    Comprehensive correlation analysis for mixed-type data.
    
    Handles:
    - Numeric-Numeric: Pearson, Spearman
    - Categorical-Categorical: Cramér's V, Chi-square
    - Numeric-Categorical: ANOVA, Point-biserial
    - Conditional dependencies
    """
    
    def __init__(
        self,
        significance_level: float = 0.05,
        weak_threshold: float = 0.3,
        moderate_threshold: float = 0.6
    ):
        """
        Initialize correlation analyzer.
        
        Args:
            significance_level: P-value threshold
            weak_threshold: Threshold for weak correlation
            moderate_threshold: Threshold for moderate correlation
        """
        self.significance_level = significance_level
        self.weak_threshold = weak_threshold
        self.moderate_threshold = moderate_threshold
    
    def analyze_correlations(
        self,
        df: pd.DataFrame,
        schema: Dict[str, Any]
    ) -> Dict[str, List[CorrelationPair]]:
        """
        Analyze all pairwise correlations.
        
        Args:
            df: Input dataframe
            schema: Column schema information
            
        Returns:
            Dictionary of correlation pairs by type
        """
        results = {
            'numeric_numeric': [],
            'categorical_categorical': [],
            'numeric_categorical': []
        }
        
        columns = list(df.columns)
        
        # Classify columns
        numeric_cols = []
        categorical_cols = []
        
        for col in columns:
            if col in schema:
                col_type = schema[col].get('type', '')
                if 'numeric' in col_type:
                    numeric_cols.append(col)
                elif 'categorical' in col_type:
                    categorical_cols.append(col)
        
        # Numeric-Numeric correlations
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:]:
                corr = self._numeric_numeric_correlation(df[col1], df[col2])
                if corr:
                    results['numeric_numeric'].append(corr)
        
        # Categorical-Categorical correlations
        for i, col1 in enumerate(categorical_cols):
            for col2 in categorical_cols[i+1:]:
                corr = self._categorical_categorical_correlation(df[col1], df[col2])
                if corr:
                    results['categorical_categorical'].append(corr)
        
        # Numeric-Categorical correlations
        for num_col in numeric_cols:
            for cat_col in categorical_cols:
                corr = self._numeric_categorical_correlation(df[num_col], df[cat_col])
                if corr:
                    results['numeric_categorical'].append(corr)
        
        return results
    
    def _numeric_numeric_correlation(
        self,
        series1: pd.Series,
        series2: pd.Series
    ) -> Optional[CorrelationPair]:
        """Calculate Pearson correlation between numeric features"""
        # Remove missing values
        mask = ~(series1.isna() | series2.isna())
        s1 = series1[mask]
        s2 = series2[mask]
        
        if len(s1) < 3:
            return None
        
        # Pearson correlation
        corr, p_value = stats.pearsonr(s1, s2)
        
        # Determine strength
        abs_corr = abs(corr)
        if abs_corr < self.weak_threshold:
            strength = 'weak'
        elif abs_corr < self.moderate_threshold:
            strength = 'moderate'
        else:
            strength = 'strong'
        
        return CorrelationPair(
            feature1=series1.name,
            feature2=series2.name,
            correlation_type='pearson',
            correlation=float(corr),
            p_value=float(p_value),
            is_significant=p_value < self.significance_level,
            strength=strength
        )
    
    def _categorical_categorical_correlation(
        self,
        series1: pd.Series,
        series2: pd.Series
    ) -> Optional[CorrelationPair]:
        """Calculate Cramér's V between categorical features"""
        # Create contingency table
        contingency = pd.crosstab(series1, series2)
        
        if contingency.size == 0:
            return None
        
        # Chi-square test
        chi2, p_value, dof, expected = chi2_contingency(contingency)
        
        # Cramér's V
        n = contingency.sum().sum()
        min_dim = min(contingency.shape[0], contingency.shape[1]) - 1
        
        if min_dim == 0:
            return None
        
        cramers_v = np.sqrt(chi2 / (n * min_dim))
        
        # Determine strength
        if cramers_v < self.weak_threshold:
            strength = 'weak'
        elif cramers_v < self.moderate_threshold:
            strength = 'moderate'
        else:
            strength = 'strong'
        
        return CorrelationPair(
            feature1=series1.name,
            feature2=series2.name,
            correlation_type='cramers_v',
            correlation=float(cramers_v),
            p_value=float(p_value),
            is_significant=p_value < self.significance_level,
            strength=strength
        )
    
    def _numeric_categorical_correlation(
        self,
        numeric_series: pd.Series,
        categorical_series: pd.Series
    ) -> Optional[CorrelationPair]:
        """Calculate correlation ratio (eta) between numeric and categorical"""
        # Remove missing values
        mask = ~(numeric_series.isna() | categorical_series.isna())
        num_data = numeric_series[mask]
        cat_data = categorical_series[mask]
        
        if len(num_data) < 3:
            return None
        
        # Group numeric by categorical
        groups = [num_data[cat_data == cat] for cat in cat_data.unique()]
        groups = [g for g in groups if len(g) > 0]
        
        if len(groups) < 2:
            return None
        
        # One-way ANOVA
        f_stat, p_value = stats.f_oneway(*groups)
        
        # Correlation ratio (eta squared)
        grand_mean = num_data.mean()
        
        # Between-group variance
        ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups)
        
        # Total variance
        ss_total = sum((num_data - grand_mean)**2)
        
        if ss_total == 0:
            return None
        
        eta_squared = ss_between / ss_total
        eta = np.sqrt(eta_squared)
        
        # Determine strength
        if eta < self.weak_threshold:
            strength = 'weak'
        elif eta < self.moderate_threshold:
            strength = 'moderate'
        else:
            strength = 'strong'
        
        return CorrelationPair(
            feature1=numeric_series.name,
            feature2=categorical_series.name,
            correlation_type='correlation_ratio',
            correlation=float(eta),
            p_value=float(p_value),
            is_significant=p_value < self.significance_level,
            strength=strength
        )
    
    def get_strong_correlations(
        self,
        correlations: Dict[str, List[CorrelationPair]],
        min_strength: str = 'moderate'
    ) -> List[CorrelationPair]:
        """
        Filter for strong correlations.
        
        Args:
            correlations: All correlations
            min_strength: Minimum strength ('weak', 'moderate', 'strong')
            
        Returns:
            List of strong correlations
        """
        strength_order = {'weak': 0, 'moderate': 1, 'strong': 2}
        min_level = strength_order[min_strength]
        
        strong_corrs = []
        
        for corr_list in correlations.values():
            for corr in corr_list:
                if strength_order[corr.strength] >= min_level and corr.is_significant:
                    strong_corrs.append(corr)
        
        # Sort by correlation strength
        strong_corrs.sort(key=lambda x: abs(x.correlation), reverse=True)
        
        return strong_corrs
    
    def build_dependency_graph(
        self,
        correlations: Dict[str, List[CorrelationPair]]
    ) -> Dict[str, List[str]]:
        """
        Build dependency graph from strong correlations.
        
        Returns:
            Dictionary mapping each feature to its dependencies
        """
        graph = {}
        
        # Get strong correlations
        strong_corrs = self.get_strong_correlations(correlations, min_strength='moderate')
        
        for corr in strong_corrs:
            # Add both directions
            if corr.feature1 not in graph:
                graph[corr.feature1] = []
            if corr.feature2 not in graph:
                graph[corr.feature2] = []
            
            graph[corr.feature1].append(corr.feature2)
            graph[corr.feature2].append(corr.feature1)
        
        return graph


if __name__ == "__main__":
    # Test correlation analyzer
    df = pd.read_csv("../data/sample.csv")
    
    # Simple schema for testing
    schema = {
        'age': {'type': 'numeric_continuous'},
        'income': {'type': 'numeric_continuous'},
        'credit_score': {'type': 'numeric_continuous'},
        'loan_amount': {'type': 'numeric_continuous'},
        'default': {'type': 'categorical_binary'},
        'region': {'type': 'categorical_nominal'}
    }
    
    analyzer = CorrelationAnalyzer()
    correlations = analyzer.analyze_correlations(df, schema)
    
    print("=== CORRELATION ANALYSIS ===\n")
    
    print("Numeric-Numeric Correlations:")
    for corr in correlations['numeric_numeric']:
        if corr.is_significant:
            print(f"  {corr.feature1} <-> {corr.feature2}:")
            print(f"    Correlation: {corr.correlation:.3f} ({corr.strength})")
            print(f"    P-value: {corr.p_value:.4f}")
    
    print("\nStrong Correlations:")
    strong = analyzer.get_strong_correlations(correlations, min_strength='moderate')
    for corr in strong:
        print(f"  {corr.feature1} <-> {corr.feature2}: {corr.correlation:.3f}")
