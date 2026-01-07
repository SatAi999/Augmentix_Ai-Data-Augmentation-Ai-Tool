"""
Rule Engine Module

Defines, parses, and applies business rules and constraints.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import ast
import operator


class RuleType(Enum):
    """Rule type enumeration"""
    RANGE = "range"  # min/max bounds
    RATIO = "ratio"  # ratio between columns
    CONDITIONAL = "conditional"  # if-then logic
    RELATIONSHIP = "relationship"  # inter-column constraints
    LOGICAL = "logical"  # custom logic expression


@dataclass
class Rule:
    """
    Constraint rule definition.
    
    Rules are validated AFTER augmentation.
    Invalid rows are rejected.
    """
    name: str
    rule_type: RuleType
    columns: List[str]
    expression: str
    description: str = ""
    severity: str = "error"  # error, warning
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'rule_type': self.rule_type.value,
            'columns': self.columns,
            'expression': self.expression,
            'description': self.description,
            'severity': self.severity,
            'metadata': self.metadata
        }


class RuleEngine:
    """
    Business rule engine for constraint enforcement.
    
    Supports:
    - Range constraints (age >= 18)
    - Ratio constraints (loan_amount <= income * 0.5)
    - Conditional rules (if premium_customer then credit_limit > 10000)
    - Relationship constraints (end_date > start_date)
    - Custom logical expressions
    """
    
    # Safe operators for expression evaluation
    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.And: lambda x, y: x and y,
        ast.Or: lambda x, y: x or y,
        ast.Not: operator.not_,
    }
    
    def __init__(self):
        """Initialize rule engine"""
        self.rules: List[Rule] = []
    
    def add_rule(self, rule: Rule) -> None:
        """Add a rule to the engine"""
        self.rules.append(rule)
    
    def add_range_rule(
        self,
        column: str,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        description: str = ""
    ) -> Rule:
        """
        Add a range constraint rule.
        
        Args:
            column: Column name
            min_value: Minimum value (inclusive)
            max_value: Maximum value (inclusive)
            description: Rule description
        """
        conditions = []
        if min_value is not None:
            conditions.append(f"{column} >= {min_value}")
        if max_value is not None:
            conditions.append(f"{column} <= {max_value}")
        
        expression = " and ".join(conditions)
        
        rule = Rule(
            name=f"range_{column}",
            rule_type=RuleType.RANGE,
            columns=[column],
            expression=expression,
            description=description or f"{column} must be in range [{min_value}, {max_value}]",
            metadata={'min': min_value, 'max': max_value}
        )
        
        self.add_rule(rule)
        return rule
    
    def add_ratio_rule(
        self,
        numerator_col: str,
        denominator_col: str,
        max_ratio: float,
        description: str = ""
    ) -> Rule:
        """
        Add a ratio constraint rule.
        
        Args:
            numerator_col: Numerator column
            denominator_col: Denominator column
            max_ratio: Maximum allowed ratio
            description: Rule description
        """
        expression = f"{numerator_col} <= {denominator_col} * {max_ratio}"
        
        rule = Rule(
            name=f"ratio_{numerator_col}_{denominator_col}",
            rule_type=RuleType.RATIO,
            columns=[numerator_col, denominator_col],
            expression=expression,
            description=description or f"{numerator_col} / {denominator_col} <= {max_ratio}",
            metadata={'max_ratio': max_ratio}
        )
        
        self.add_rule(rule)
        return rule
    
    def add_conditional_rule(
        self,
        condition: str,
        then_expression: str,
        columns: List[str],
        description: str = ""
    ) -> Rule:
        """
        Add a conditional rule (if-then).
        
        Args:
            condition: IF condition
            then_expression: THEN requirement
            columns: Involved columns
            description: Rule description
        """
        expression = f"({condition}) implies ({then_expression})"
        
        rule = Rule(
            name=f"conditional_{len(self.rules)}",
            rule_type=RuleType.CONDITIONAL,
            columns=columns,
            expression=expression,
            description=description or f"If {condition} then {then_expression}",
            metadata={'condition': condition, 'then': then_expression}
        )
        
        self.add_rule(rule)
        return rule
    
    def validate_row(self, row: pd.Series) -> Dict[str, Any]:
        """
        Validate a single row against all rules.
        
        Args:
            row: Data row
            
        Returns:
            Validation result with passed/failed rules
        """
        results = {
            'valid': True,
            'passed_rules': [],
            'failed_rules': [],
            'errors': []
        }
        
        for rule in self.rules:
            try:
                passed = self._evaluate_rule(rule, row)
                
                if passed:
                    results['passed_rules'].append(rule.name)
                else:
                    results['failed_rules'].append(rule.name)
                    results['errors'].append({
                        'rule': rule.name,
                        'expression': rule.expression,
                        'description': rule.description
                    })
                    
                    if rule.severity == 'error':
                        results['valid'] = False
            
            except Exception as e:
                # Rule evaluation error
                results['errors'].append({
                    'rule': rule.name,
                    'error': str(e)
                })
                results['valid'] = False
        
        return results
    
    def validate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate all rows in dataframe.
        
        Args:
            df: Input dataframe
            
        Returns:
            Boolean mask of valid rows
        """
        valid_mask = pd.Series([True] * len(df), index=df.index)
        
        for idx, row in df.iterrows():
            result = self.validate_row(row)
            valid_mask[idx] = result['valid']
        
        return valid_mask
    
    def filter_valid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter dataframe to only valid rows.
        
        Args:
            df: Input dataframe
            
        Returns:
            Filtered dataframe with only valid rows
        """
        valid_mask = self.validate_dataframe(df)
        return df[valid_mask].copy()
    
    def _evaluate_rule(self, rule: Rule, row: pd.Series) -> bool:
        """Evaluate a rule against a row"""
        
        if rule.rule_type == RuleType.CONDITIONAL:
            # Handle conditional rules (implies logic)
            condition = rule.metadata.get('condition', '')
            then_expr = rule.metadata.get('then', '')
            
            # Evaluate condition
            condition_result = self._safe_eval(condition, row)
            
            # If condition is false, rule passes (vacuous truth)
            if not condition_result:
                return True
            
            # If condition is true, check then clause
            return self._safe_eval(then_expr, row)
        
        else:
            # Direct evaluation
            return self._safe_eval(rule.expression, row)
    
    def _safe_eval(self, expression: str, row: pd.Series) -> bool:
        """
        Safely evaluate expression with row data.
        
        Uses AST parsing to prevent code injection.
        """
        # Create namespace with row data
        namespace = dict(row)
        
        # Add safe functions
        namespace.update({
            'abs': abs,
            'min': min,
            'max': max,
            'round': round
        })
        
        try:
            # Parse expression
            tree = ast.parse(expression, mode='eval')
            
            # Evaluate using safe operators
            result = self._eval_node(tree.body, namespace)
            
            return bool(result)
        
        except Exception as e:
            raise ValueError(f"Failed to evaluate expression '{expression}': {e}")
    
    def _eval_node(self, node: ast.AST, namespace: Dict[str, Any]) -> Any:
        """Recursively evaluate AST node"""
        
        if isinstance(node, ast.Constant):
            return node.value
        
        elif isinstance(node, ast.Name):
            return namespace.get(node.id, 0)
        
        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, namespace)
            right = self._eval_node(node.right, namespace)
            op = self.SAFE_OPERATORS.get(type(node.op))
            
            if op is None:
                raise ValueError(f"Unsupported operator: {type(node.op)}")
            
            return op(left, right)
        
        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, namespace)
            op = self.SAFE_OPERATORS.get(type(node.op))
            
            if op is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op)}")
            
            return op(operand)
        
        elif isinstance(node, ast.Compare):
            left = self._eval_node(node.left, namespace)
            
            for op, comparator in zip(node.ops, node.comparators):
                right = self._eval_node(comparator, namespace)
                op_func = self.SAFE_OPERATORS.get(type(op))
                
                if op_func is None:
                    raise ValueError(f"Unsupported comparison: {type(op)}")
                
                if not op_func(left, right):
                    return False
                
                left = right
            
            return True
        
        elif isinstance(node, ast.BoolOp):
            op = self.SAFE_OPERATORS.get(type(node.op))
            
            if op is None:
                raise ValueError(f"Unsupported boolean operator: {type(node.op)}")
            
            values = [self._eval_node(v, namespace) for v in node.values]
            
            result = values[0]
            for v in values[1:]:
                result = op(result, v)
            
            return result
        
        else:
            raise ValueError(f"Unsupported AST node: {type(node)}")
    
    def get_rules_summary(self) -> Dict[str, Any]:
        """Get summary of all rules"""
        return {
            'total_rules': len(self.rules),
            'by_type': {
                rule_type.value: sum(1 for r in self.rules if r.rule_type == rule_type)
                for rule_type in RuleType
            },
            'by_severity': {
                'error': sum(1 for r in self.rules if r.severity == 'error'),
                'warning': sum(1 for r in self.rules if r.severity == 'warning')
            },
            'rules': [r.to_dict() for r in self.rules]
        }


if __name__ == "__main__":
    # Test rule engine
    print("=== RULE ENGINE TEST ===\n")
    
    engine = RuleEngine()
    
    # Add range rules
    engine.add_range_rule('age', min_value=18, max_value=100)
    engine.add_range_rule('credit_score', min_value=300, max_value=850)
    
    # Add ratio rule
    engine.add_ratio_rule('loan_amount', 'income', max_ratio=0.5)
    
    # Test data
    valid_row = pd.Series({
        'age': 35,
        'income': 50000,
        'credit_score': 720,
        'loan_amount': 20000
    })
    
    invalid_row = pd.Series({
        'age': 150,  # Invalid
        'income': 50000,
        'credit_score': 720,
        'loan_amount': 30000  # Invalid (> 0.5 * income)
    })
    
    print("Valid row validation:")
    result = engine.validate_row(valid_row)
    print(f"  Valid: {result['valid']}")
    print(f"  Passed: {result['passed_rules']}")
    print()
    
    print("Invalid row validation:")
    result = engine.validate_row(invalid_row)
    print(f"  Valid: {result['valid']}")
    print(f"  Failed: {result['failed_rules']}")
    print(f"  Errors: {result['errors']}")
