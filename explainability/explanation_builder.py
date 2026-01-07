"""
Explanation Builder Module

Builds human-readable explanations for augmentation decisions.
"""

import json
from typing import Dict, List, Any, Optional


class ExplanationBuilder:
    """
    Generates natural language explanations for augmentation.
    
    This is where LLaMA would be used (if integrated) to convert
    structured logs into narratives. For now, uses template-based approach.
    """
    
    def __init__(self):
        """Initialize explanation builder"""
        pass
    
    def explain_augmentation_decision(
        self,
        column: str,
        method: str,
        reason: str,
        parameters: Dict[str, Any]
    ) -> str:
        """
        Explain why a specific augmentation was chosen.
        
        Args:
            column: Column name
            method: Augmentation method
            reason: Reason for choice
            parameters: Method parameters
            
        Returns:
            Natural language explanation
        """
        explanation = f"**Column: {column}**\n\n"
        explanation += f"Selected augmentation method: **{method}**\n\n"
        explanation += f"Reason: {reason}\n\n"
        
        if parameters:
            explanation += "Parameters:\n"
            for key, value in parameters.items():
                explanation += f"  - {key}: {value}\n"
        
        return explanation
    
    def explain_constraint_enforcement(
        self,
        constraints: List[Dict[str, Any]],
        violations: List[Dict[str, Any]]
    ) -> str:
        """
        Explain constraint enforcement.
        
        Args:
            constraints: List of applied constraints
            violations: List of violations found
            
        Returns:
            Explanation text
        """
        explanation = "### Constraint Enforcement\n\n"
        
        explanation += f"**Total constraints applied:** {len(constraints)}\n"
        explanation += f"**Violations found:** {len(violations)}\n\n"
        
        if violations:
            explanation += "**Violated Constraints:**\n"
            for v in violations[:5]:  # Limit to 5
                explanation += f"  - {v.get('rule', 'Unknown')}: {v.get('description', '')}\n"
        else:
            explanation += "✓ All constraints satisfied\n"
        
        return explanation
    
    def explain_distribution_preservation(
        self,
        test_results: Dict[str, Any]
    ) -> str:
        """
        Explain distribution testing results.
        
        Args:
            test_results: Results from distribution tests
            
        Returns:
            Explanation text
        """
        explanation = "### Distribution Preservation\n\n"
        
        all_passed = test_results.get('all_passed', False)
        
        if all_passed:
            explanation += "✓ **All distribution tests passed**\n\n"
            explanation += "The augmented data successfully preserves the statistical "
            explanation += "properties of the original dataset.\n\n"
        else:
            explanation += "⚠️ **Some distribution tests failed**\n\n"
        
        # Numeric tests
        numeric_tests = test_results.get('numeric_tests', [])
        if numeric_tests:
            explanation += "**Numeric Features:**\n"
            for test in numeric_tests[:5]:
                status = "✓" if test['passed'] else "✗"
                explanation += f"  {status} {test['column']}: "
                explanation += f"{test['test_name']} (p={test['p_value']:.4f})\n"
        
        return explanation
    
    def explain_performance_impact(
        self,
        original_metrics: Dict[str, float],
        augmented_metrics: Dict[str, float],
        improvement: Dict[str, Any]
    ) -> str:
        """
        Explain performance impact.
        
        Args:
            original_metrics: Original model metrics
            augmented_metrics: Augmented model metrics
            improvement: Improvement details
            
        Returns:
            Explanation text
        """
        explanation = "### Performance Impact\n\n"
        
        improved = improvement.get('improved', False)
        
        if improved:
            explanation += "✓ **Augmentation improved model performance**\n\n"
        else:
            explanation += "⚠️ **Augmentation did not improve performance**\n\n"
        
        explanation += "**Metrics Comparison:**\n\n"
        explanation += "| Metric | Original | Augmented | Change |\n"
        explanation += "|--------|----------|-----------|--------|\n"
        
        for metric in original_metrics.keys():
            orig = original_metrics[metric]
            aug = augmented_metrics.get(metric, 0)
            delta = aug - orig
            delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
            
            explanation += f"| {metric} | {orig:.4f} | {aug:.4f} | {delta_str} |\n"
        
        return explanation
    
    def build_full_report(
        self,
        summary: Dict[str, Any],
        augmentation_details: List[Dict[str, Any]],
        validation_results: Dict[str, Any],
        performance_results: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Build complete augmentation report.
        
        Args:
            summary: Augmentation summary
            augmentation_details: Detailed augmentation operations
            validation_results: Validation test results
            performance_results: Optional performance comparison
            
        Returns:
            Full markdown report
        """
        report = "# AUGMENTIX-AI Augmentation Report\n\n"
        
        report += f"**Session Start:** {summary.get('session_start', 'N/A')}\n\n"
        
        # Summary section
        report += "## Summary\n\n"
        report += f"- **Columns Augmented:** {summary.get('n_augmented_columns', 0)}\n"
        report += f"- **Total Samples Generated:** {summary.get('total_samples_generated', 0)}\n"
        report += f"- **Successful Operations:** {summary.get('successful_events', 0)}\n"
        report += f"- **Failed Operations:** {summary.get('failed_events', 0)}\n\n"
        
        # Augmentation details
        report += "## Augmentation Operations\n\n"
        augmented_cols = summary.get('augmented_columns', [])
        report += f"Augmented columns: {', '.join(augmented_cols)}\n\n"
        
        # Validation
        report += "## Validation Results\n\n"
        if validation_results.get('all_passed', False):
            report += "✓ **All validation tests passed**\n\n"
        else:
            report += "⚠️ **Some validation tests failed**\n\n"
        
        # Performance
        if performance_results:
            report += self.explain_performance_impact(
                performance_results.get('original', {}),
                performance_results.get('augmented', {}),
                performance_results.get('improvement', {})
            )
        
        report += "\n---\n"
        report += "*Generated by AUGMENTIX-AI*\n"
        
        return report


if __name__ == "__main__":
    # Test explanation builder
    print("=== EXPLANATION BUILDER TEST ===\n")
    
    builder = ExplanationBuilder()
    
    # Test decision explanation
    decision_explanation = builder.explain_augmentation_decision(
        column='age',
        method='gaussian_noise',
        reason='Column has continuous distribution suitable for noise injection',
        parameters={'intensity': 0.1, 'preserve_range': True}
    )
    
    print(decision_explanation)
    print("\n" + "="*60 + "\n")
    
    # Test performance explanation
    perf_explanation = builder.explain_performance_impact(
        original_metrics={'accuracy': 0.85, 'f1_score': 0.83},
        augmented_metrics={'accuracy': 0.88, 'f1_score': 0.86},
        improvement={'improved': True}
    )
    
    print(perf_explanation)
