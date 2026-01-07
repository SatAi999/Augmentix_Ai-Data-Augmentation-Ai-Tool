"""
Augmentation Explainer Agent

Converts augmentation logs into human-readable narratives.
"""

from typing import Dict, List, Any, Optional


class AugmentationExplainer:
    """
    Generates natural language explanations.
    """
    
    def __init__(self, llm_client: Optional[Any] = None):
        self.llm_client = llm_client
    
    def explain(
        self,
        augmentation_log: Dict[str, Any],
        policy: Dict[str, Any]
    ) -> str:
        """Generate explanation"""
        
        explanation = "# Augmentation Explanation\n\n"
        
        explanation += f"**Strategy:** {policy.get('strategy', 'N/A')}\n"
        explanation += f"**Intensity:** {policy.get('intensity', 0)}\n\n"
        
        explanation += f"**Rationale:** {policy.get('rationale', 'N/A')}\n\n"
        
        explanation += "## Operations Performed\n\n"
        
        summary = augmentation_log.get('summary', {})
        explanation += f"- Columns augmented: {summary.get('n_augmented_columns', 0)}\n"
        explanation += f"- Samples generated: {summary.get('total_samples_generated', 0)}\n"
        
        return explanation
