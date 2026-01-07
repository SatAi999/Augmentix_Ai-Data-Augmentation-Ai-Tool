"""
Distribution Tests Module

Statistical tests to validate distribution preservation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from scipy import stats
from dataclasses import dataclass, asdict


@dataclass
class TestResult:
    """Statistical test result"""
    test_name: str
    statistic: float
    p_value: float
    passed: bool
    column: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DistributionTester:
    """
    Statistical tests for distribution validation.
    
    Tests:
    - Kolmogorov-Smirnov (continuous distributions)
    - Chi-square (categorical distributions)
    - Mann-Whitney U (non-parametric)
    - Wasserstein distance
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize tester.
        
        Args:
            significance_level: Alpha for hypothesis tests
        """
        self.significance_level = significance_level
        self.test_results: List[TestResult] = []
    
    def test_numeric_column(
        self,
        original: pd.Series,
        augmented: pd.Series,
        test_type: str = 'ks'
    ) -> TestResult:
        """
        Test if augmented data preserves distribution.
        
        Args:
            original: Original data
            augmented: Augmented data
            test_type: 'ks' or 'mannwhitney'
            
        Returns:
            Test result
        """
        orig_clean = original.dropna()
        aug_clean = augmented.dropna()
        
        if test_type == 'ks':
            # Kolmogorov-Smirnov test
            statistic, p_value = stats.ks_2samp(orig_clean, aug_clean)
            test_name = 'Kolmogorov-Smirnov'
        
        elif test_type == 'mannwhitney':
            # Mann-Whitney U test
            statistic, p_value = stats.mannwhitneyu(orig_clean, aug_clean)
            test_name = 'Mann-Whitney U'
        
        else:
            raise ValueError(f"Unknown test type: {test_type}")
        
        result = TestResult(
            test_name=test_name,
            statistic=float(statistic),
            p_value=float(p_value),
            passed=p_value > self.significance_level,
            column=original.name
        )
        
        self.test_results.append(result)
        return result
    
    def test_categorical_column(
        self,
        original: pd.Series,
        augmented: pd.Series
    ) -> TestResult:
        """
        Test categorical distribution preservation.
        
        Args:
            original: Original data
            augmented: Augmented data
            
        Returns:
            Chi-square test result
        """
        # Get value counts
        orig_counts = original.value_counts()
        aug_counts = augmented.value_counts()
        
        # Align categories
        all_categories = set(orig_counts.index) | set(aug_counts.index)
        
        orig_aligned = np.array([orig_counts.get(cat, 0) for cat in all_categories])
        aug_aligned = np.array([aug_counts.get(cat, 0) for cat in all_categories])
        
        # Normalize to expected frequencies
        orig_freq = orig_aligned / orig_aligned.sum()
        expected = orig_freq * aug_aligned.sum()
        
        # Chi-square test
        statistic, p_value = stats.chisquare(aug_aligned, expected)
        
        result = TestResult(
            test_name='Chi-square',
            statistic=float(statistic),
            p_value=float(p_value),
            passed=p_value > self.significance_level,
            column=original.name
        )
        
        self.test_results.append(result)
        return result
    
    def compute_wasserstein_distance(
        self,
        original: pd.Series,
        augmented: pd.Series
    ) -> float:
        """
        Compute Wasserstein (Earth Mover's) distance.
        
        Lower values indicate better distribution match.
        
        Args:
            original: Original data
            augmented: Augmented data
            
        Returns:
            Wasserstein distance
        """
        orig_clean = original.dropna().values
        aug_clean = augmented.dropna().values
        
        distance = stats.wasserstein_distance(orig_clean, aug_clean)
        
        return float(distance)
    
    def test_all_columns(
        self,
        original_df: pd.DataFrame,
        augmented_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Test all columns.
        
        Args:
            original_df: Original dataframe
            augmented_df: Augmented dataframe
            
        Returns:
            Comprehensive test results
        """
        results = {
            'numeric_tests': [],
            'categorical_tests': [],
            'wasserstein_distances': {},
            'all_passed': True
        }
        
        for col in original_df.columns:
            if col not in augmented_df.columns:
                continue
            
            if pd.api.types.is_numeric_dtype(original_df[col]):
                # Numeric tests
                ks_result = self.test_numeric_column(
                    original_df[col],
                    augmented_df[col],
                    test_type='ks'
                )
                results['numeric_tests'].append(ks_result.to_dict())
                
                # Wasserstein distance
                distance = self.compute_wasserstein_distance(
                    original_df[col],
                    augmented_df[col]
                )
                results['wasserstein_distances'][col] = distance
                
                if not ks_result.passed:
                    results['all_passed'] = False
            
            else:
                # Categorical test
                chi_result = self.test_categorical_column(
                    original_df[col],
                    augmented_df[col]
                )
                results['categorical_tests'].append(chi_result.to_dict())
                
                if not chi_result.passed:
                    results['all_passed'] = False
        
        return results
    
    def get_test_summary(self) -> Dict[str, Any]:
        """Get summary of all tests"""
        if not self.test_results:
            return {'message': 'No tests performed'}
        
        passed = sum(1 for r in self.test_results if r.passed)
        total = len(self.test_results)
        
        return {
            'total_tests': total,
            'passed': passed,
            'failed': total - passed,
            'pass_rate': passed / total if total > 0 else 0,
            'results': [r.to_dict() for r in self.test_results]
        }


if __name__ == "__main__":
    # Test distribution tester
    print("=== DISTRIBUTION TESTER TEST ===\n")
    
    np.random.seed(42)
    
    # Create original data
    original = pd.DataFrame({
        'numeric1': np.random.normal(100, 15, 500),
        'numeric2': np.random.exponential(10, 500),
        'category': np.random.choice(['A', 'B', 'C'], 500, p=[0.5, 0.3, 0.2])
    })
    
    # Create augmented data (similar distribution)
    augmented = pd.DataFrame({
        'numeric1': np.random.normal(100, 15, 300),
        'numeric2': np.random.exponential(10, 300),
        'category': np.random.choice(['A', 'B', 'C'], 300, p=[0.5, 0.3, 0.2])
    })
    
    tester = DistributionTester(significance_level=0.05)
    results = tester.test_all_columns(original, augmented)
    
    print(f"All tests passed: {results['all_passed']}")
    print(f"\nNumeric tests: {len(results['numeric_tests'])}")
    for test in results['numeric_tests']:
        print(f"  {test['column']}: {test['test_name']} p={test['p_value']:.4f} ({'PASS' if test['passed'] else 'FAIL'})")
    
    print(f"\nWasserstein distances:")
    for col, dist in results['wasserstein_distances'].items():
        print(f"  {col}: {dist:.4f}")
