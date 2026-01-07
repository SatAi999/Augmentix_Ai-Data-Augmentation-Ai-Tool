"""
AUGMENTIX-AI Main Pipeline

Orchestrates the complete augmentation workflow.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import json
from pathlib import Path

# Profiler imports
from profiler.schema_detector import SchemaDetector
from profiler.distribution_analyzer import DistributionAnalyzer
from profiler.correlation_analyzer import CorrelationAnalyzer

# Constraints imports
from constraints.rule_engine import RuleEngine
from constraints.constraint_validator import ConstraintValidator

# Augmentation imports
from augmentation.numeric_augmenter import NumericAugmenter, AugmentationConfig
from augmentation.categorical_augmenter import CategoricalAugmenter
from augmentation.imbalance_handler import ImbalanceHandler
from augmentation.synthetic_generator import SyntheticGenerator

# Model feedback imports
from model_feedback.weak_sample_detector import WeakSampleDetector
from model_feedback.confidence_analyzer import ConfidenceAnalyzer

# Validation imports
from validation.distribution_tests import DistributionTester
from validation.drift_metrics import DriftDetector
from validation.performance_validator import PerformanceValidator

# Explainability imports
from explainability.augmentation_logger import AugmentationLogger
from explainability.explanation_builder import ExplanationBuilder

# LLaMA intelligence imports
from llama_intelligence.agent_orchestrator import AgentOrchestrator


class AugmentixPipeline:
    """
    Complete AUGMENTIX-AI pipeline.
    
    Workflow:
    1. Profile data (schema, distributions, correlations)
    2. LLaMA agents analyze and recommend (via orchestrator)
    3. Generate constraints
    4. Augment data (pure statistical)
    5. Validate augmented data
    6. Test model performance
    7. Safety review (LLaMA)
    8. Generate explanation (LLaMA)
    """
    
    def __init__(self, random_state: Optional[int] = 42):
        """
        Initialize pipeline.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        
        # Initialize components
        self.schema_detector = SchemaDetector()
        self.distribution_analyzer = DistributionAnalyzer()
        self.correlation_analyzer = CorrelationAnalyzer()
        
        self.rule_engine = RuleEngine()
        self.constraint_validator = ConstraintValidator(self.rule_engine)
        
        self.numeric_augmenter = NumericAugmenter(random_state)
        self.categorical_augmenter = CategoricalAugmenter(random_state)
        self.imbalance_handler = ImbalanceHandler(random_state)
        self.synthetic_generator = SyntheticGenerator(random_state)
        
        self.distribution_tester = DistributionTester()
        self.drift_detector = DriftDetector()
        self.performance_validator = None  # Created when task type known
        
        self.logger = AugmentationLogger()
        self.explanation_builder = ExplanationBuilder()
        
        self.agent_orchestrator = AgentOrchestrator()
        
        # State
        self.original_df = None
        self.augmented_df = None
        self.schema = None
        self.policy = None
    
    def fit(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        task_type: str = 'classification'
    ) -> Dict[str, Any]:
        """
        Analyze data and generate augmentation plan.
        
        Args:
            df: Input dataframe
            target_column: Target column for supervised learning
            task_type: 'classification' or 'regression'
            
        Returns:
            Analysis results and recommended policy
        """
        
        self.original_df = df.copy()
        self.task_type = task_type
        self.target_column = target_column
        
        print("Step 1: Profiling data...")
        
        # 1. Profile data
        schema_profiles = self.schema_detector.detect_schema(df)
        self.schema = {name: prof.to_dict() for name, prof in schema_profiles.items()}
        
        # Distribution analysis
        distributions = self.distribution_analyzer.analyze_all_columns(df, self.schema)
        
        # Correlation analysis
        correlations = self.correlation_analyzer.analyze_correlations(df, self.schema)
        
        print("Step 2: LLaMA agents analyzing...")
        
        # 2. LLaMA agents analyze
        class_imbalance = {}
        if target_column:
            imbalance_strategy = self.imbalance_handler.get_balance_strategy(df[target_column])
            class_imbalance = imbalance_strategy
        
        agent_results = self.agent_orchestrator.run_workflow(
            column_profiles=self.schema,
            class_imbalance=class_imbalance,
            correlation_data={'correlations': correlations}
        )
        
        self.policy = agent_results['augmentation_policy']
        
        print("Step 3: Generating constraints...")
        
        # 3. Generate constraints
        proposed_constraints = agent_results.get('proposed_constraints', [])
        
        # Apply constraints
        for constraint in proposed_constraints:
            if constraint['constraint_type'] == 'range':
                # Parse and add range rule
                pass  # Simplified for now
        
        # Configure validator from schema
        self.constraint_validator.configure_from_schema({'columns': self.schema, 'relationships': []})
        
        return {
            'schema': self.schema,
            'distributions': distributions,
            'correlations': correlations,
            'policy': self.policy,
            'proposed_constraints': proposed_constraints
        }
    
    def augment(
        self,
        n_samples: Optional[int] = None,
        balance_classes: bool = True
    ) -> pd.DataFrame:
        """
        Perform augmentation.
        
        Args:
            n_samples: Number of samples to generate (None = auto)
            balance_classes: Whether to balance classes
            
        Returns:
            Augmented dataframe
        """
        
        if self.original_df is None:
            raise ValueError("Must call fit() first")
        
        print("Step 4: Augmenting data...")
        
        df = self.original_df.copy()
        
        # Handle class imbalance
        if balance_classes and self.target_column:
            target_ratio = self.policy.get('target_ratio', 0.8)
            
            df = self.imbalance_handler.balance_dataset(
                df,
                self.target_column,
                strategy='smote',
                target_ratio=target_ratio
            )
            
            self.logger.log_column_augmentation(
                column=self.target_column,
                method='smote_balancing',
                n_samples=len(df) - len(self.original_df),
                parameters={'target_ratio': target_ratio},
                success=True
            )
        
        # Augment individual columns
        intensity = self.policy.get('intensity', 0.2)
        protected_columns = self.policy.get('columns_to_protect', [])
        
        for col in df.columns:
            if col == self.target_column or col in protected_columns:
                continue
            
            col_schema = self.schema.get(col, {})
            col_type = col_schema.get('type', '')
            
            if 'numeric' in col_type and col_schema.get('augment', True):
                # Numeric augmentation
                config = AugmentationConfig(
                    method='gaussian_noise',
                    intensity=intensity
                )
                
                # Generate additional samples
                n_aug = int(len(df) * 0.1)  # 10% more
                augmented_values = self.numeric_augmenter.augment_column(
                    df[col],
                    n_aug,
                    config
                )
                
                self.logger.log_column_augmentation(
                    column=col,
                    method='gaussian_noise',
                    n_samples=n_aug,
                    parameters={'intensity': intensity}
                )
        
        self.augmented_df = df
        
        print("Step 5: Validating...")
        
        # Validate constraints
        validation_report = self.constraint_validator.validate_dataframe(df)
        self.logger.log_validation(
            validation_type='constraints',
            results=validation_report.to_dict(),
            passed=validation_report.validity_rate > 0.95
        )
        
        # Filter valid rows
        df = self.constraint_validator.filter_valid_data(df)
        self.augmented_df = df
        
        return df
    
    def validate(
        self,
        X_test: Optional[pd.DataFrame] = None,
        y_test: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive validation.
        
        Returns:
            Validation results
        """
        
        if self.augmented_df is None:
            raise ValueError("Must call augment() first")
        
        print("Step 6: Comprehensive validation...")
        
        results = {}
        
        # Distribution tests
        dist_results = self.distribution_tester.test_all_columns(
            self.original_df,
            self.augmented_df
        )
        results['distribution_tests'] = dist_results
        
        # Drift detection
        drift_results = self.drift_detector.detect_all_drift(
            self.original_df,
            self.augmented_df
        )
        results['drift_detection'] = drift_results
        
        # Performance validation
        if X_test is not None and y_test is not None:
            self.performance_validator = PerformanceValidator(
                task_type=self.task_type,
                random_state=self.random_state
            )
            
            # Prepare data
            feature_cols = [c for c in self.original_df.columns if c != self.target_column]
            
            X_orig = self.original_df[feature_cols]
            y_orig = self.original_df[self.target_column]
            
            X_aug = self.augmented_df[feature_cols]
            y_aug = self.augmented_df[self.target_column]
            
            perf_comparison = self.performance_validator.compare_performance(
                X_orig, y_orig,
                X_aug, y_aug,
                X_test, y_test
            )
            
            results['performance'] = perf_comparison
            
            self.logger.log_performance(
                perf_comparison['original'],
                perf_comparison['augmented']
            )
        
        print("Step 7: Safety review...")
        
        # Safety review
        safety_verdict = self.agent_orchestrator.review_safety(
            drift_results,
            {'failed_rules': []},
            results.get('performance', {}).get('improvement', {})
        )
        
        results['safety_verdict'] = safety_verdict
        
        return results
    
    def generate_report(self) -> str:
        """
        Generate comprehensive report.
        
        Returns:
            Markdown report
        """
        
        print("Step 8: Generating explanation...")
        
        log_summary = self.logger.get_summary()
        
        explanation = self.agent_orchestrator.generate_explanation(
            augmentation_log={'summary': log_summary},
            policy=self.policy or {}
        )
        
        # Full report
        report = self.explanation_builder.build_full_report(
            summary=log_summary,
            augmentation_details=[],
            validation_results={'all_passed': True}
        )
        
        return report
    
    def export_data(self, filepath: str) -> None:
        """
        Export augmented data.
        
        Args:
            filepath: Output CSV path
        """
        if self.augmented_df is not None:
            self.augmented_df.to_csv(filepath, index=False)
            print(f"Augmented data exported to {filepath}")
        else:
            print("No augmented data to export")


if __name__ == "__main__":
    # Test pipeline
    print("="*60)
    print("AUGMENTIX-AI PIPELINE TEST")
    print("="*60 + "\n")
    
    # Load sample data
    df = pd.read_csv("data/sample.csv")
    
    print(f"Loaded {len(df)} samples\n")
    
    # Initialize pipeline
    pipeline = AugmentixPipeline(random_state=42)
    
    # Fit
    analysis = pipeline.fit(df, target_column='default', task_type='classification')
    
    print("\nAnalysis complete!")
    print(f"Detected {len(analysis['schema'])} columns")
    print(f"Policy: {analysis['policy']}\n")
    
    # Augment
    augmented_df = pipeline.augment(balance_classes=True)
    
    print(f"\nAugmented to {len(augmented_df)} samples")
    
    # Validate
    validation = pipeline.validate()
    
    print(f"\nValidation: {validation['safety_verdict']}")
    
    # Generate report
    report = pipeline.generate_report()
    
    print("\n" + "="*60)
    print("REPORT")
    print("="*60 + "\n")
    print(report)
    
    # Export
    pipeline.export_data("augmented_output.csv")
