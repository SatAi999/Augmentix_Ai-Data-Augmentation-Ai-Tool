#!/usr/bin/env python3
"""
Quick Start Example for AUGMENTIX-AI

This script demonstrates the complete workflow.
"""

from pipeline import AugmentixPipeline
import pandas as pd
from pathlib import Path

def main():
    """Main quick start example"""
    
    print("=" * 80)
    print("AUGMENTIX-AI - Quick Start Example")
    print("=" * 80)
    print()
    
    # 1. Load data
    print("📤 Step 1: Loading sample data...")
    data_path = Path(__file__).parent / "data" / "sample.csv"
    df = pd.read_csv(data_path)
    
    print(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"   Columns: {list(df.columns)}")
    print()
    
    # 2. Initialize pipeline
    print("🔧 Step 2: Initializing pipeline...")
    pipeline = AugmentixPipeline(random_state=42)
    print("✅ Pipeline ready")
    print()
    
    # 3. Analyze data
    print("🔍 Step 3: Profiling data...")
    analysis = pipeline.fit(
        df,
        target_column='default',
        task_type='classification'
    )
    
    print("✅ Profiling complete")
    print(f"\n📊 Schema detected:")
    for col, info in list(analysis['schema'].items())[:3]:
        print(f"   - {col}: {info.get('type', 'unknown')}")
    
    print(f"\n🎯 Augmentation Policy:")
    policy = analysis.get('policy', {})
    print(f"   Strategy: {policy.get('strategy', 'N/A')}")
    print(f"   Intensity: {policy.get('intensity', 0):.2f}")
    print(f"   Rationale: {policy.get('rationale', 'N/A')[:80]}...")
    print()
    
    # 4. Augment
    print("🚀 Step 4: Augmenting data...")
    augmented_df = pipeline.augment(balance_classes=True)
    
    original_count = len(df)
    augmented_count = len(augmented_df)
    increase = augmented_count - original_count
    
    print(f"✅ Augmentation complete")
    print(f"   Original: {original_count} samples")
    print(f"   Augmented: {augmented_count} samples (+{increase})")
    print()
    
    # 5. Validate
    print("✅ Step 5: Validating quality...")
    validation = pipeline.validate()
    
    verdict = validation.get('safety_verdict', {})
    verdict_status = verdict.get('verdict', 'UNKNOWN')
    
    print(f"✅ Validation complete")
    print(f"\n🎯 Safety Verdict: {verdict_status}")
    print(f"   Message: {verdict.get('message', 'N/A')}")
    
    # Distribution tests
    dist_tests = validation.get('distribution_tests', {})
    if dist_tests.get('all_passed', False):
        print(f"   Distribution Tests: ✅ PASSED")
    else:
        print(f"   Distribution Tests: ⚠️  SOME FAILED")
    
    # Drift
    drift = validation.get('drift_detection', {})
    if drift.get('has_significant_drift', False):
        print(f"   Drift Detection: ⚠️  DRIFT DETECTED")
    else:
        print(f"   Drift Detection: ✅ NO DRIFT")
    print()
    
    # 6. Generate report
    print("📄 Step 6: Generating report...")
    report = pipeline.generate_report()
    
    print("✅ Report generated")
    print()
    
    # 7. Export
    print("💾 Step 7: Exporting results...")
    output_path = Path(__file__).parent / "augmented_output.csv"
    pipeline.export_data(str(output_path))
    
    print(f"✅ Exported to: {output_path}")
    print()
    
    # Summary
    print("=" * 80)
    print("🎉 Quick Start Complete!")
    print("=" * 80)
    print()
    print("Next steps:")
    print("  1. Review the augmented data: augmented_output.csv")
    print("  2. Try the Streamlit UI: cd ui && streamlit run streamlit_app.py")
    print("  3. Read the full documentation: README.md")
    print()
    print("For production use:")
    print("  - Customize config.yaml")
    print("  - Add your own constraints")
    print("  - Enable LLaMA intelligence (set llama.enabled: true in config.yaml)")
    print()


if __name__ == "__main__":
    main()
