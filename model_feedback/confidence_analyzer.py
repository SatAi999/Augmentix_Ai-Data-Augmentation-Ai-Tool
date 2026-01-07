"""
Confidence Analyzer Module

Analyzes model confidence and uncertainty across the dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from scipy.stats import entropy


class ConfidenceAnalyzer:
    """
    Analyzes model confidence patterns and uncertainty.
    
    Provides:
    - Confidence distribution analysis
    - Uncertainty quantification
    - Calibration assessment
    - Region-based confidence mapping
    """
    
    def __init__(self):
        """Initialize confidence analyzer"""
        self.confidence_stats = None
        self.calibration_bins = 10
    
    def analyze_confidence_distribution(
        self,
        probabilities: np.ndarray,
        y_true: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Analyze confidence score distribution.
        
        Args:
            probabilities: Predicted probabilities (n_samples, n_classes)
            y_true: True labels (optional, for calibration)
            
        Returns:
            Confidence analysis results
        """
        # Max probability as confidence
        confidence = np.max(probabilities, axis=1)
        
        # Entropy as uncertainty measure
        uncertainty = entropy(probabilities.T)
        
        stats = {
            'mean_confidence': float(np.mean(confidence)),
            'std_confidence': float(np.std(confidence)),
            'min_confidence': float(np.min(confidence)),
            'max_confidence': float(np.max(confidence)),
            'median_confidence': float(np.median(confidence)),
            'mean_uncertainty': float(np.mean(uncertainty)),
            'std_uncertainty': float(np.std(uncertainty))
        }
        
        # Confidence distribution buckets
        bins = np.linspace(0, 1, 11)
        hist, _ = np.histogram(confidence, bins=bins)
        stats['confidence_histogram'] = hist.tolist()
        stats['confidence_bins'] = bins.tolist()
        
        # If true labels provided, compute calibration
        if y_true is not None:
            predictions = np.argmax(probabilities, axis=1)
            stats['calibration'] = self._compute_calibration(
                confidence, predictions, y_true
            )
        
        self.confidence_stats = stats
        return stats
    
    def _compute_calibration(
        self,
        confidence: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compute calibration metrics.
        
        Calibration: Does 70% confidence actually mean 70% accuracy?
        """
        bins = np.linspace(0, 1, self.calibration_bins + 1)
        
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(self.calibration_bins):
            # Samples in this confidence bin
            mask = (confidence >= bins[i]) & (confidence < bins[i+1])
            
            if mask.sum() > 0:
                bin_accuracy = (predictions[mask] == y_true[mask]).mean()
                bin_confidence = confidence[mask].mean()
                bin_count = mask.sum()
                
                bin_accuracies.append(float(bin_accuracy))
                bin_confidences.append(float(bin_confidence))
                bin_counts.append(int(bin_count))
            else:
                bin_accuracies.append(0.0)
                bin_confidences.append(0.0)
                bin_counts.append(0)
        
        # Expected Calibration Error (ECE)
        ece = 0.0
        total_samples = len(confidence)
        
        for i in range(self.calibration_bins):
            if bin_counts[i] > 0:
                weight = bin_counts[i] / total_samples
                ece += weight * abs(bin_accuracies[i] - bin_confidences[i])
        
        return {
            'bin_accuracies': bin_accuracies,
            'bin_confidences': bin_confidences,
            'bin_counts': bin_counts,
            'expected_calibration_error': float(ece),
            'is_well_calibrated': ece < 0.1
        }
    
    def identify_uncertain_regions(
        self,
        X: pd.DataFrame,
        probabilities: np.ndarray,
        uncertainty_threshold: float = 0.7
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Identify regions of high uncertainty.
        
        Args:
            X: Features
            probabilities: Predicted probabilities
            uncertainty_threshold: Entropy threshold
            
        Returns:
            Mask of uncertain samples and statistics
        """
        # Calculate uncertainty (entropy)
        uncertainty = entropy(probabilities.T)
        
        # Normalize to [0, 1]
        max_entropy = np.log(probabilities.shape[1])
        normalized_uncertainty = uncertainty / max_entropy
        
        # Identify uncertain samples
        uncertain_mask = normalized_uncertainty > uncertainty_threshold
        
        stats = {
            'n_uncertain': int(uncertain_mask.sum()),
            'uncertainty_rate': float(uncertain_mask.mean()),
            'mean_uncertainty': float(np.mean(normalized_uncertainty)),
            'uncertain_indices': np.where(uncertain_mask)[0].tolist()
        }
        
        return uncertain_mask, stats
    
    def compute_prediction_stability(
        self,
        probabilities_list: List[np.ndarray]
    ) -> np.ndarray:
        """
        Compute prediction stability across multiple runs.
        
        Args:
            probabilities_list: List of probability arrays from different runs
            
        Returns:
            Stability score per sample (lower = less stable)
        """
        # Stack probabilities
        probs_stack = np.stack(probabilities_list, axis=0)  # (n_runs, n_samples, n_classes)
        
        # Compute variance across runs
        prob_variance = np.var(probs_stack, axis=0)  # (n_samples, n_classes)
        
        # Mean variance as stability measure
        stability = 1.0 - np.mean(prob_variance, axis=1)
        
        return stability
    
    def suggest_confidence_based_weights(
        self,
        probabilities: np.ndarray,
        strategy: str = 'inverse_confidence'
    ) -> np.ndarray:
        """
        Suggest sample weights based on confidence.
        
        Args:
            probabilities: Predicted probabilities
            strategy: Weighting strategy
            
        Returns:
            Sample weights
        """
        confidence = np.max(probabilities, axis=1)
        
        if strategy == 'inverse_confidence':
            # Weight inversely proportional to confidence
            weights = 1.0 / (confidence + 0.1)
        
        elif strategy == 'uncertainty':
            # Weight by uncertainty
            uncertainty = entropy(probabilities.T)
            weights = uncertainty / (uncertainty.sum() + 1e-10)
        
        else:
            # Uniform weights
            weights = np.ones(len(probabilities))
        
        # Normalize
        weights = weights / weights.sum()
        
        return weights


if __name__ == "__main__":
    # Test confidence analyzer
    print("=== CONFIDENCE ANALYZER TEST ===\n")
    
    # Simulate predictions
    np.random.seed(42)
    
    # Well-calibrated predictions
    n_samples = 1000
    n_classes = 3
    
    # Create synthetic probabilities
    probabilities = np.random.dirichlet(alpha=[2, 1, 1], size=n_samples)
    predictions = np.argmax(probabilities, axis=1)
    
    # Create ground truth (add some errors)
    y_true = predictions.copy()
    error_mask = np.random.random(n_samples) < 0.2
    y_true[error_mask] = (y_true[error_mask] + 1) % n_classes
    
    # Analyze
    analyzer = ConfidenceAnalyzer()
    results = analyzer.analyze_confidence_distribution(probabilities, y_true)
    
    print(f"Mean Confidence: {results['mean_confidence']:.3f}")
    print(f"Mean Uncertainty: {results['mean_uncertainty']:.3f}")
    
    if 'calibration' in results:
        calib = results['calibration']
        print(f"\nCalibration:")
        print(f"  ECE: {calib['expected_calibration_error']:.3f}")
        print(f"  Well calibrated: {calib['is_well_calibrated']}")
    
    # Identify uncertain regions
    X_dummy = pd.DataFrame(np.random.randn(n_samples, 5))
    uncertain_mask, uncertain_stats = analyzer.identify_uncertain_regions(
        X_dummy, probabilities
    )
    
    print(f"\nUncertain samples: {uncertain_stats['n_uncertain']}")
    print(f"Uncertainty rate: {uncertain_stats['uncertainty_rate']:.2%}")
