"""
Drift Metrics Module

Detects distribution drift in augmented data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
from dataclasses import dataclass, asdict


@dataclass
class DriftReport:
    """Drift detection report"""
    column: str
    drift_score: float
    is_drifted: bool
    drift_type: str  # 'mean', 'std', 'distribution'
    original_value: float
    augmented_value: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DriftDetector:
    """
    Detects distribution drift between original and augmented data.
    
    Methods:
    - Population Stability Index (PSI)
    - Mean/Std drift
    - Quantile drift
    - KL divergence
    """
    
    def __init__(self, drift_threshold: float = 0.1):
        """
        Initialize drift detector with adaptive thresholds.
        
        Args:
            drift_threshold: Base threshold for acceptable drift
        """
        self.base_drift_threshold = drift_threshold
        self.drift_threshold = drift_threshold
        self.drift_reports: List[DriftReport] = []
    
    def compute_psi(
        self,
        original: pd.Series,
        augmented: pd.Series,
        bins: int = 10
    ) -> float:
        """
        Compute Population Stability Index (PSI).
        
        PSI measures distribution shift:
        - PSI < 0.1: No significant change
        - 0.1 <= PSI < 0.2: Moderate change
        - PSI >= 0.2: Significant change
        
        Args:
            original: Original distribution
            augmented: Augmented distribution
            bins: Number of bins
            
        Returns:
            PSI score
        """
        # Create bins based on original data
        _, bin_edges = np.histogram(original.dropna(), bins=bins)
        
        # Get counts for both distributions
        orig_counts, _ = np.histogram(original.dropna(), bins=bin_edges)
        aug_counts, _ = np.histogram(augmented.dropna(), bins=bin_edges)
        
        # Convert to percentages
        orig_pct = orig_counts / orig_counts.sum()
        aug_pct = aug_counts / aug_counts.sum()
        
        # Add small constant to avoid division by zero
        orig_pct = orig_pct + 1e-10
        aug_pct = aug_pct + 1e-10
        
        # Calculate PSI
        psi = np.sum((aug_pct - orig_pct) * np.log(aug_pct / orig_pct))
        
        return float(psi)
    
    def detect_mean_drift(
        self,
        original: pd.Series,
        augmented: pd.Series
    ) -> DriftReport:
        """
        Detect drift in mean.
        
        Args:
            original: Original data
            augmented: Augmented data
            
        Returns:
            Drift report
        """
        orig_mean = original.mean()
        aug_mean = augmented.mean()
        
        # Relative difference
        drift_score = abs(aug_mean - orig_mean) / (abs(orig_mean) + 1e-10)
        
        report = DriftReport(
            column=original.name,
            drift_score=float(drift_score),
            is_drifted=drift_score > self.drift_threshold,
            drift_type='mean',
            original_value=float(orig_mean),
            augmented_value=float(aug_mean)
        )
        
        self.drift_reports.append(report)
        return report
    
    def detect_std_drift(
        self,
        original: pd.Series,
        augmented: pd.Series
    ) -> DriftReport:
        """
        Detect drift in standard deviation.
        
        Args:
            original: Original data
            augmented: Augmented data
            
        Returns:
            Drift report
        """
        orig_std = original.std()
        aug_std = augmented.std()
        
        # Relative difference
        drift_score = abs(aug_std - orig_std) / (orig_std + 1e-10)
        
        report = DriftReport(
            column=original.name,
            drift_score=float(drift_score),
            is_drifted=drift_score > self.drift_threshold,
            drift_type='std',
            original_value=float(orig_std),
            augmented_value=float(aug_std)
        )
        
        self.drift_reports.append(report)
        return report
    
    def detect_distribution_drift(
        self,
        original: pd.Series,
        augmented: pd.Series
    ) -> DriftReport:
        """
        Detect overall distribution drift using PSI.
        
        Args:
            original: Original data
            augmented: Augmented data
            
        Returns:
            Drift report
        """
        psi = self.compute_psi(original, augmented)
        
        # PSI thresholds
        if psi < 0.1:
            is_drifted = False
        elif psi < 0.2:
            is_drifted = False  # Moderate, acceptable
        else:
            is_drifted = True  # Significant
        
        report = DriftReport(
            column=original.name,
            drift_score=float(psi),
            is_drifted=is_drifted,
            drift_type='distribution',
            original_value=0.0,
            augmented_value=float(psi)
        )
        
        self.drift_reports.append(report)
        return report
    
    def detect_all_drift(
        self,
        original_df: pd.DataFrame,
        augmented_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Detect drift across all columns with adaptive thresholds.
        
        Args:
            original_df: Original dataframe
            augmented_df: Augmented dataframe
            
        Returns:
            Comprehensive drift report
        """
        # Adaptive threshold based on sample size
        n_samples = len(original_df)
        if n_samples < 50:
            self.drift_threshold = self.base_drift_threshold * 2.0  # Much more lenient
        elif n_samples < 100:
            self.drift_threshold = self.base_drift_threshold * 1.5
        elif n_samples < 200:
            self.drift_threshold = self.base_drift_threshold * 1.2
        else:
            self.drift_threshold = self.base_drift_threshold
        
        results = {
            'drifted_columns': [],
            'drift_reports': [],
            'has_significant_drift': False,
            'adaptive_threshold': self.drift_threshold,
            'sample_size': n_samples
        }
        
        numeric_cols = original_df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col not in augmented_df.columns:
                continue
            
            # Check mean drift
            mean_report = self.detect_mean_drift(
                original_df[col],
                augmented_df[col]
            )
            
            # Check std drift
            std_report = self.detect_std_drift(
                original_df[col],
                augmented_df[col]
            )
            
            # Check distribution drift
            dist_report = self.detect_distribution_drift(
                original_df[col],
                augmented_df[col]
            )
            
            # Aggregate
            if mean_report.is_drifted or std_report.is_drifted or dist_report.is_drifted:
                results['drifted_columns'].append(col)
                results['has_significant_drift'] = True
            
            results['drift_reports'].extend([
                mean_report.to_dict(),
                std_report.to_dict(),
                dist_report.to_dict()
            ])
        
        return results
    
    def get_drift_summary(self) -> Dict[str, Any]:
        """Get drift summary"""
        if not self.drift_reports:
            return {'message': 'No drift detection performed'}
        
        drifted = sum(1 for r in self.drift_reports if r.is_drifted)
        total = len(self.drift_reports)
        
        return {
            'total_checks': total,
            'drifted': drifted,
            'drift_rate': drifted / total if total > 0 else 0,
            'reports': [r.to_dict() for r in self.drift_reports]
        }


if __name__ == "__main__":
    # Test drift detector
    print("=== DRIFT DETECTOR TEST ===\n")
    
    np.random.seed(42)
    
    # Original data
    original = pd.DataFrame({
        'feature1': np.random.normal(100, 15, 500),
        'feature2': np.random.exponential(10, 500)
    })
    
    # Augmented with slight drift
    augmented = pd.DataFrame({
        'feature1': np.random.normal(105, 16, 500),  # Slight mean and std shift
        'feature2': np.random.exponential(10, 500)   # No drift
    })
    
    detector = DriftDetector(drift_threshold=0.1)
    results = detector.detect_all_drift(original, augmented)
    
    print(f"Has significant drift: {results['has_significant_drift']}")
    print(f"Drifted columns: {results['drifted_columns']}")
    print()
    
    for report in results['drift_reports']:
        if report['is_drifted']:
            print(f"{report['column']} ({report['drift_type']}):")
            print(f"  Drift score: {report['drift_score']:.4f}")
            print(f"  Original: {report['original_value']:.2f}")
            print(f"  Augmented: {report['augmented_value']:.2f}")
