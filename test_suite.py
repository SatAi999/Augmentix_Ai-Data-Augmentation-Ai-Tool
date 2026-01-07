#!/usr/bin/env python3
"""
Test Suite for AUGMENTIX-AI

Runs basic tests on all core modules.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add parent to path
sys.path.append(str(Path(__file__).parent))

def test_profiler():
    """Test profiler module"""
    print("Testing Profiler...")
    
    from profiler.schema_detector import SchemaDetector
    from profiler.distribution_analyzer import DistributionAnalyzer
    from profiler.correlation_analyzer import CorrelationAnalyzer
    
    # Load sample data
    df = pd.read_csv("data/sample.csv")
    
    # Test schema detection
    detector = SchemaDetector()
    schema = detector.detect_schema(df)
    assert len(schema) == len(df.columns), "Schema detection failed"
    
    # Test distribution fitting
    analyzer = DistributionAnalyzer()
    fits = analyzer.fit_distributions(df['age'].dropna().values)
    assert len(fits) > 0, "Distribution fitting failed"
    
    # Test correlation
    corr_analyzer = CorrelationAnalyzer()
    numeric_corrs = corr_analyzer.detect_numeric_correlations(df)
    assert isinstance(numeric_corrs, list), "Correlation analysis failed"
    
    print("✅ Profiler tests passed\n")


def test_constraints():
    """Test constraints module"""
    print("Testing Constraints...")
    
    from constraints.rule_engine import RuleEngine
    from constraints.constraint_validator import ConstraintValidator
    
    # Create test data
    df = pd.DataFrame({
        'age': [25, 30, 150],  # 150 should fail
        'income': [50000, 60000, 70000],
        'loan': [10000, 20000, 50000]  # Last one might violate ratio
    })
    
    # Test rule engine
    engine = RuleEngine()
    engine.add_range_rule('age', min_value=18, max_value=100)
    engine.add_ratio_rule('loan', 'income', max_ratio=0.5)
    
    validator = ConstraintValidator(engine)
    violations = validator.validate(df)
    
    assert len(violations) > 0, "Should detect violations"
    
    # Test filtering
    valid_df = validator.filter_valid_data(df)
    assert len(valid_df) < len(df), "Should filter invalid rows"
    
    print("✅ Constraints tests passed\n")


def test_augmentation():
    """Test augmentation module"""
    print("Testing Augmentation...")
    
    from augmentation.numeric_augmenter import NumericAugmenter
    from augmentation.categorical_augmenter import CategoricalAugmenter
    from augmentation.imbalance_handler import ImbalanceHandler
    
    # Load sample data
    df = pd.read_csv("data/sample.csv")
    
    # Test numeric augmentation
    num_augmenter = NumericAugmenter(random_state=42)
    augmented = num_augmenter.augment_gaussian_noise(
        df[['age', 'income']].copy(),
        columns=['age', 'income'],
        intensity=0.1
    )
    assert len(augmented) == len(df), "Numeric augmentation failed"
    
    # Test categorical augmentation
    cat_augmenter = CategoricalAugmenter(random_state=42)
    augmented = cat_augmenter.augment_probabilistic(
        df[['region', 'education']].copy(),
        columns=['region', 'education']
    )
    assert len(augmented) == len(df), "Categorical augmentation failed"
    
    # Test imbalance handling
    handler = ImbalanceHandler(random_state=42)
    balanced = handler.balance_dataset(
        df,
        target_col='default',
        strategy='smote',
        target_ratio=0.8
    )
    assert len(balanced) >= len(df), "Imbalance handling failed"
    
    print("✅ Augmentation tests passed\n")


def test_validation():
    """Test validation module"""
    print("Testing Validation...")
    
    from validation.distribution_tests import DistributionTester
    from validation.drift_metrics import DriftDetector
    
    # Create original and augmented data
    np.random.seed(42)
    original = np.random.normal(50, 10, 100)
    augmented = np.random.normal(50, 10, 100)  # Similar distribution
    
    # Test distribution testing
    tester = DistributionTester()
    result = tester.test_numeric_column(original, augmented, 'test_col')
    assert result['ks_test']['statistic'] >= 0, "Distribution test failed"
    
    # Test drift detection
    df_original = pd.DataFrame({'col1': original})
    df_augmented = pd.DataFrame({'col1': augmented})
    
    detector = DriftDetector()
    drift_results = detector.detect_drift(df_original, df_augmented)
    assert 'col1' in drift_results, "Drift detection failed"
    
    print("✅ Validation tests passed\n")


def test_explainability():
    """Test explainability module"""
    print("Testing Explainability...")
    
    from explainability.augmentation_logger import AugmentationLogger
    from explainability.explanation_builder import ExplanationBuilder
    
    # Test logger
    logger = AugmentationLogger()
    logger.log_event("test_event", {"param": "value"})
    logs = logger.get_logs()
    assert len(logs) > 0, "Logging failed"
    
    # Test explanation builder
    builder = ExplanationBuilder(logger)
    explanation = builder.build_operation_summary()
    assert len(explanation) > 0, "Explanation building failed"
    
    print("✅ Explainability tests passed\n")


def test_pipeline():
    """Test main pipeline"""
    print("Testing Pipeline...")
    
    from pipeline import AugmentixPipeline
    
    # Load data
    df = pd.read_csv("data/sample.csv")
    
    # Initialize pipeline
    pipeline = AugmentixPipeline(random_state=42)
    
    # Test fit
    analysis = pipeline.fit(
        df,
        target_column='default',
        task_type='classification'
    )
    assert 'schema' in analysis, "Pipeline fit failed"
    assert 'policy' in analysis, "Policy generation failed"
    
    # Test augmentation
    augmented = pipeline.augment(balance_classes=True)
    assert len(augmented) >= len(df), "Pipeline augmentation failed"
    
    # Test validation
    validation = pipeline.validate()
    assert 'safety_verdict' in validation, "Pipeline validation failed"
    
    # Test report generation
    report = pipeline.generate_report()
    assert len(report) > 0, "Report generation failed"
    
    print("✅ Pipeline tests passed\n")


def main():
    """Run all tests"""
    print("=" * 80)
    print("AUGMENTIX-AI Test Suite")
    print("=" * 80)
    print()
    
    tests = [
        ("Profiler", test_profiler),
        ("Constraints", test_constraints),
        ("Augmentation", test_augmentation),
        ("Validation", test_validation),
        ("Explainability", test_explainability),
        ("Pipeline", test_pipeline)
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"❌ {name} tests FAILED: {str(e)}\n")
            failed += 1
    
    print("=" * 80)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 80)
    
    if failed == 0:
        print("🎉 All tests passed!")
        return 0
    else:
        print("⚠️  Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
