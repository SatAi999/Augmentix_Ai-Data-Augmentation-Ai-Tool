"""
Policy Reasoner Agent

Determines augmentation strategy based on data characteristics.
"""

from typing import Dict, List, Any, Optional
import json


class PolicyReasoner:
    """
    LLaMA-powered augmentation policy reasoning.
    
    Decides:
    - Which columns to augment
    - Augmentation intensity
    - Which classes to oversample
    - Risk mitigation strategies
    """
    
    def __init__(self, llm_client: Optional[Any] = None):
        self.llm_client = llm_client
    
    def reason_policy(
        self,
        class_imbalance: Dict[str, Any],
        correlation_strength: Dict[str, List[Any]],
        model_confidence: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Reason about augmentation policy.
        
        Returns policy decisions, NOT data generation.
        """
        
        if self.llm_client:
            policy = self._llm_reason(class_imbalance, correlation_strength, model_confidence)
        else:
            policy = self._rule_based_reason(class_imbalance)
        
        return policy
    
    def _rule_based_reason(self, class_imbalance: Dict[str, Any]) -> Dict[str, Any]:
        """Rule-based policy reasoning with adaptive parameters"""
        
        imbalance_ratio = class_imbalance.get('current_ratio', 1.0)
        minority_classes = class_imbalance.get('minority_classes', [])
        class_distribution = class_imbalance.get('class_distribution', {})
        
        # Calculate total samples for adaptive intensity
        n_samples = sum(class_distribution.values()) if class_distribution else 100
        
        # Reduce intensity for small datasets
        size_multiplier = min(1.0, n_samples / 200)
        
        if imbalance_ratio < 0.3:
            strategy = "aggressive_smote"
            intensity = 0.2 * size_multiplier  # Reduced from 0.3
            target_ratio = 0.7
        elif imbalance_ratio < 0.6:
            strategy = "moderate_oversample"
            intensity = 0.1 * size_multiplier  # Reduced from 0.2
            target_ratio = 0.8
        else:
            strategy = "light_augmentation"
            intensity = 0.05 * size_multiplier  # Reduced from 0.1
            target_ratio = 1.0
        
        return {
            'strategy': strategy,
            'intensity': intensity,
            'target_ratio': target_ratio,
            'classes_to_augment': minority_classes,
            'columns_to_protect': [],
            'rationale': f"Imbalance ratio {imbalance_ratio:.2f} with {n_samples} samples suggests {strategy} (intensity={intensity:.3f})"
        }


if __name__ == "__main__":
    reasoner = PolicyReasoner()
    
    imbalance_info = {
        'current_ratio': 0.25,
        'minority_classes': [1],
        'class_distribution': {0: 800, 1: 200}
    }
    
    policy = reasoner.reason_policy(imbalance_info, {})
    print(json.dumps(policy, indent=2))
