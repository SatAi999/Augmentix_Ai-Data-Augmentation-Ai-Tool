"""
Constraint Validator Module

Validates augmented data against constraints and business rules.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

from .rule_engine import RuleEngine, Rule, RuleType


@dataclass
class ValidationReport:
    """Validation report for augmented data"""
    total_rows: int
    valid_rows: int
    invalid_rows: int
    validity_rate: float
    rule_violations: Dict[str, int]
    constraint_violations: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConstraintValidator:
    """
    Comprehensive constraint validation for augmented data.
    
    Validates:
    - Business rules (from RuleEngine)
    - Statistical constraints (distributions, correlations)
    - Domain constraints (physical limits, logical consistency)
    """
    
    def __init__(self, rule_engine: Optional[RuleEngine] = None):
        """
        Initialize validator.
        
        Args:
            rule_engine: Optional pre-configured rule engine
        """
        self.rule_engine = rule_engine or RuleEngine()
        self.validation_history: List[ValidationReport] = []
    
    def configure_from_schema(self, schema: Dict[str, Any]) -> None:
        """
        Configure rules from schema definition.
        
        Args:
            schema: Schema dictionary with constraint definitions
        """
        columns = schema.get('columns', {})
        
        for col_name, col_info in columns.items():
            # Add range constraints
            constraints = col_info.get('constraints', {})
            
            if 'min' in constraints or 'max' in constraints:
                self.rule_engine.add_range_rule(
                    column=col_name,
                    min_value=constraints.get('min'),
                    max_value=constraints.get('max'),
                    description=f"Range constraint for {col_name}"
                )
        
        # Add relationship constraints
        relationships = schema.get('relationships', [])
        
        for rel in relationships:
            if rel['type'] == 'conditional':
                # Parse conditional rule
                rule_expr = rel.get('rule', '')
                columns = rel.get('columns', [])
                
                # Simple parsing for ratio rules
                if '<=' in rule_expr and '*' in rule_expr:
                    # e.g., "loan_amount <= income * 0.5"
                    parts = rule_expr.replace(' ', '').split('<=')
                    if len(parts) == 2:
                        left = parts[0]
                        right_parts = parts[1].split('*')
                        if len(right_parts) == 2:
                            self.rule_engine.add_ratio_rule(
                                numerator_col=left,
                                denominator_col=right_parts[0],
                                max_ratio=float(right_parts[1]),
                                description=f"Ratio constraint: {rule_expr}"
                            )
    
    def validate_dataframe(
        self,
        df: pd.DataFrame,
        return_invalid: bool = False
    ) -> ValidationReport:
        """
        Validate entire dataframe.
        
        Args:
            df: Input dataframe
            return_invalid: Whether to return invalid rows
            
        Returns:
            Validation report
        """
        total_rows = len(df)
        
        # Validate all rows
        valid_mask = self.rule_engine.validate_dataframe(df)
        
        valid_rows = valid_mask.sum()
        invalid_rows = total_rows - valid_rows
        validity_rate = valid_rows / total_rows if total_rows > 0 else 0
        
        # Count violations by rule
        rule_violations = {}
        constraint_violations = []
        
        for idx, row in df[~valid_mask].iterrows():
            result = self.rule_engine.validate_row(row)
            
            for failed_rule in result['failed_rules']:
                rule_violations[failed_rule] = rule_violations.get(failed_rule, 0) + 1
            
            # Record violation details
            if result['errors']:
                constraint_violations.append({
                    'row_index': idx,
                    'errors': result['errors']
                })
        
        report = ValidationReport(
            total_rows=total_rows,
            valid_rows=valid_rows,
            invalid_rows=invalid_rows,
            validity_rate=validity_rate,
            rule_violations=rule_violations,
            constraint_violations=constraint_violations[:100]  # Limit details
        )
        
        self.validation_history.append(report)
        
        return report
    
    def filter_valid_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter to only valid rows.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dataframe with only valid rows
        """
        return self.rule_engine.filter_valid_rows(df)
    
    def validate_and_fix(
        self,
        df: pd.DataFrame,
        max_attempts: int = 3
    ) -> pd.DataFrame:
        """
        Validate and attempt to fix violations.
        
        For now, simply filters invalid rows.
        Future: intelligent correction strategies.
        
        Args:
            df: Input dataframe
            max_attempts: Maximum correction attempts
            
        Returns:
            Valid dataframe
        """
        return self.filter_valid_data(df)
    
    def check_statistical_constraints(
        self,
        original_df: pd.DataFrame,
        augmented_df: pd.DataFrame,
        tolerance: float = 0.1
    ) -> Dict[str, Any]:
        """
        Check if augmented data preserves statistical properties.
        
        Args:
            original_df: Original dataset
            augmented_df: Augmented dataset
            tolerance: Acceptable deviation ratio
            
        Returns:
            Statistical validation results
        """
        results = {
            'passed': True,
            'checks': []
        }
        
        numeric_cols = original_df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col not in augmented_df.columns:
                continue
            
            orig_mean = original_df[col].mean()
            aug_mean = augmented_df[col].mean()
            
            orig_std = original_df[col].std()
            aug_std = augmented_df[col].std()
            
            # Check mean deviation
            mean_deviation = abs(aug_mean - orig_mean) / (orig_mean + 1e-10)
            mean_passed = mean_deviation <= tolerance
            
            # Check std deviation
            std_deviation = abs(aug_std - orig_std) / (orig_std + 1e-10)
            std_passed = std_deviation <= tolerance
            
            check = {
                'column': col,
                'mean_passed': mean_passed,
                'mean_deviation': float(mean_deviation),
                'std_passed': std_passed,
                'std_deviation': float(std_deviation)
            }
            
            results['checks'].append(check)
            
            if not (mean_passed and std_passed):
                results['passed'] = False
        
        return results
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """Get summary of validation history"""
        if not self.validation_history:
            return {'message': 'No validations performed yet'}
        
        latest = self.validation_history[-1]
        
        return {
            'latest_validation': latest.to_dict(),
            'total_validations': len(self.validation_history),
            'average_validity_rate': np.mean([r.validity_rate for r in self.validation_history]),
            'rule_engine_summary': self.rule_engine.get_rules_summary()
        }


if __name__ == "__main__":
    # Test constraint validator
    print("=== CONSTRAINT VALIDATOR TEST ===\n")
    
    # Create test data
    df = pd.DataFrame({
        'age': [25, 150, 30, 40, -5],
        'income': [50000, 60000, 70000, 80000, 90000],
        'credit_score': [700, 720, 900, 650, 500],
        'loan_amount': [20000, 25000, 30000, 35000, 50000]
    })
    
    # Create validator
    validator = ConstraintValidator()
    
    # Add rules
    validator.rule_engine.add_range_rule('age', min_value=18, max_value=100)
    validator.rule_engine.add_range_rule('credit_score', min_value=300, max_value=850)
    validator.rule_engine.add_ratio_rule('loan_amount', 'income', max_ratio=0.5)
    
    # Validate
    report = validator.validate_dataframe(df)
    
    print(f"Total rows: {report.total_rows}")
    print(f"Valid rows: {report.valid_rows}")
    print(f"Invalid rows: {report.invalid_rows}")
    print(f"Validity rate: {report.validity_rate:.2%}")
    print(f"\nRule violations: {report.rule_violations}")
    
    # Filter valid data
    valid_df = validator.filter_valid_data(df)
    print(f"\nFiltered to {len(valid_df)} valid rows")
