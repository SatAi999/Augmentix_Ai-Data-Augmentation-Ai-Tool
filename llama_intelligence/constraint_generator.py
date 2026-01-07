"""
Constraint Generator Agent

Uses LLaMA to propose business rules and constraints.
"""

from typing import Dict, List, Any, Optional
import json


class ConstraintGenerator:
    """
    LLaMA-powered constraint generation.
    
    Proposes business rules based on:
    - Schema analysis
    - Statistical properties
    - Domain knowledge
    """
    
    def __init__(self, llm_client: Optional[Any] = None):
        """
        Initialize constraint generator.
        
        Args:
            llm_client: Optional LLaMA client
        """
        self.llm_client = llm_client
    
    def generate_constraints(
        self,
        column_profiles: Dict[str, Any],
        semantic_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Generate constraint proposals.
        
        Args:
            column_profiles: Column statistics
            semantic_analysis: Semantic analysis from SchemaSemanticAnalyzer
            
        Returns:
            List of proposed constraints
        """
        
        if self.llm_client:
            constraints = self._llm_generate(column_profiles, semantic_analysis)
        else:
            constraints = self._rule_based_generate(column_profiles)
        
        return constraints
    
    def _llm_generate(
        self,
        column_profiles: Dict[str, Any],
        semantic_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Use LLaMA to generate constraints"""
        
        prompt = f"""
You are a data quality expert. Based on the following dataset schema, propose business constraints.

Schema:
{json.dumps(column_profiles, indent=2)}

Semantic Analysis:
{json.dumps(semantic_analysis, indent=2)}

Generate constraints in JSON format:

[
  {{
    "constraint_type": "range|ratio|conditional",
    "columns": ["column1", "column2"],
    "rule": "expression",
    "rationale": "why this constraint makes sense"
  }},
  ...
]

Constraints should be:
- Logical and business-relevant
- Based on data characteristics
- Enforceable
- Not overly restrictive

Output ONLY valid JSON array.
"""
        
        # Placeholder for actual LLaMA call
        return []
    
    def _rule_based_generate(
        self,
        column_profiles: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Fallback rule-based constraint generation"""
        
        constraints = []
        
        for col_name, profile in column_profiles.items():
            col_type = profile.get('type', '')
            
            # Range constraints for numeric
            if 'numeric' in col_type:
                if 'min' in profile and 'max' in profile:
                    constraints.append({
                        'constraint_type': 'range',
                        'columns': [col_name],
                        'rule': f"{col_name} >= {profile['min']} and {col_name} <= {profile['max']}",
                        'rationale': f"Values should stay within observed range"
                    })
                
                # Domain-specific ranges
                if 'age' in col_name.lower():
                    constraints.append({
                        'constraint_type': 'range',
                        'columns': [col_name],
                        'rule': f"{col_name} >= 0 and {col_name} <= 120",
                        'rationale': "Age must be within human lifespan"
                    })
                
                elif 'score' in col_name.lower():
                    if profile.get('max', 100) <= 100:
                        constraints.append({
                            'constraint_type': 'range',
                            'columns': [col_name],
                            'rule': f"{col_name} >= 0 and {col_name} <= 100",
                            'rationale': "Score typically ranges 0-100"
                        })
        
        # Inter-column constraints
        col_names = list(column_profiles.keys())
        
        # Find potential ratio constraints
        for i, col1 in enumerate(col_names):
            for col2 in col_names[i+1:]:
                if self._is_ratio_candidate(col1, col2):
                    constraints.append({
                        'constraint_type': 'ratio',
                        'columns': [col1, col2],
                        'rule': f"{col1} <= {col2} * 0.5",
                        'rationale': f"{col1} should not exceed 50% of {col2}"
                    })
        
        return constraints
    
    def _is_ratio_candidate(self, col1: str, col2: str) -> bool:
        """Check if two columns might have a ratio relationship"""
        
        ratio_pairs = [
            ('loan', 'income'),
            ('debt', 'income'),
            ('expense', 'revenue'),
            ('commission', 'sales')
        ]
        
        col1_lower = col1.lower()
        col2_lower = col2.lower()
        
        for key1, key2 in ratio_pairs:
            if key1 in col1_lower and key2 in col2_lower:
                return True
            if key2 in col1_lower and key1 in col2_lower:
                return True
        
        return False


if __name__ == "__main__":
    # Test constraint generator
    print("=== CONSTRAINT GENERATOR TEST ===\n")
    
    profiles = {
        'age': {
            'type': 'numeric_continuous',
            'min': 18,
            'max': 85,
            'mean': 42
        },
        'income': {
            'type': 'numeric_continuous',
            'min': 20000,
            'max': 200000,
            'mean': 65000
        },
        'loan_amount': {
            'type': 'numeric_continuous',
            'min': 5000,
            'max': 100000,
            'mean': 30000
        }
    }
    
    generator = ConstraintGenerator()
    constraints = generator.generate_constraints(profiles, {})
    
    print("Generated Constraints:")
    print(json.dumps(constraints, indent=2))
