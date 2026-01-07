"""
Safety Reviewer Agent

Reviews augmentation results for safety and quality.
"""

from typing import Dict, Any, Optional


class SafetyReviewer:
    """
    Reviews augmentation safety.
    
    Returns: SAFE / WARNING / REJECT
    """
    
    def __init__(self, llm_client: Optional[Any] = None):
        self.llm_client = llm_client
    
    def review(
        self,
        drift_metrics: Dict[str, Any],
        constraint_violations: Dict[str, Any],
        performance_delta: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Review augmentation safety with adaptive criteria.
        """
        
        has_drift = drift_metrics.get('has_significant_drift', False)
        has_violations = len(constraint_violations.get('failed_rules', [])) > 0
        performance_improved = performance_delta.get('improved', False)
        
        # Get sample size for adaptive thresholds
        n_samples = drift_metrics.get('sample_size', 100)
        adaptive_threshold = drift_metrics.get('adaptive_threshold', 0.1)
        drifted_count = len(drift_metrics.get('drifted_columns', []))
        
        # More lenient for small datasets
        if n_samples < 50:
            if has_drift and performance_improved:
                return {
                    'verdict': 'WARNING',
                    'message': f'Drift detected ({drifted_count} columns) but acceptable for small dataset (n={n_samples}). Performance improved. Adaptive threshold: {adaptive_threshold:.3f}'
                }
            elif has_drift:
                return {
                    'verdict': 'WARNING',
                    'message': f'Drift detected ({drifted_count} columns) in small dataset (n={n_samples}). Consider using more samples or reducing intensity. Adaptive threshold: {adaptive_threshold:.3f}'
                }
        elif n_samples < 200:
            if has_drift and not performance_improved:
                return {
                    'verdict': 'WARNING',
                    'message': f'Moderate drift detected ({drifted_count} columns) without performance gain. Dataset size: {n_samples}. Try reducing augmentation intensity.'
                }
        
        # Original logic for larger datasets
        if has_drift or has_violations:
            if not performance_improved:
                return {
                    'verdict': 'REJECT',
                    'message': f'Significant drift ({drifted_count} columns) or violations detected without performance improvement'
                }
            else:
                return {
                    'verdict': 'WARNING',
                    'message': 'Some issues detected but performance improved'
                }
        else:
            return {
                'verdict': 'SAFE',
                'message': 'Augmentation validated successfully - distributions preserved, no violations'
            }


if __name__ == "__main__":
    reviewer = SafetyReviewer()
    
    verdict = reviewer.review(
        drift_metrics={'has_significant_drift': False},
        constraint_violations={'failed_rules': []},
        performance_delta={'improved': True}
    )
    
    print(verdict)
