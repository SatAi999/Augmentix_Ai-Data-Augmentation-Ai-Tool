"""
AUGMENTIX-AI Streamlit UI

Professional web interface for tabular data augmentation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import json
import os

# Add parent directory to path
parent_dir = str(Path(__file__).parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Change to parent directory for imports
os.chdir(parent_dir)

from pipeline import AugmentixPipeline


# Page config
st.set_page_config(
    page_title="AUGMENTIX-AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .success-box {
        background: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background: #fff3cd;
        border: 1px solid #ffc107;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🔬 AUGMENTIX-AI</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Intelligent Tabular Data Augmentation Platform</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100/667eea/ffffff?text=AUGMENTIX-AI", 
                 use_container_width=True)
        
        st.markdown("---")
        
        st.markdown("### 📊 Navigation")
        page = st.radio(
            "",
            ["🏠 Home", "📤 Upload Data", "🔍 Profile", "⚙️ Configure", 
             "🚀 Augment", "✅ Validate", "📄 Report"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        st.markdown("### ℹ️ About")
        st.markdown("""
        **AUGMENTIX-AI** is a production-grade, research-inspired platform for
        intelligent tabular data augmentation.
        
        **Features:**
        - Statistical augmentation
        - Constraint enforcement
        - Model-aware generation
        - LLaMA-powered reasoning
        - Comprehensive validation
        """)
    
    # Initialize session state
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'augmented_df' not in st.session_state:
        st.session_state.augmented_df = None
    if 'analysis' not in st.session_state:
        st.session_state.analysis = None
    
    # Route to pages
    if "Home" in page:
        show_home()
    elif "Upload" in page:
        show_upload()
    elif "Profile" in page:
        show_profile()
    elif "Configure" in page:
        show_configure()
    elif "Augment" in page:
        show_augment()
    elif "Validate" in page:
        show_validate()
    elif "Report" in page:
        show_report()


def show_home():
    """Home page"""
    
    st.markdown("## Welcome to AUGMENTIX-AI")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🎯 Smart Augmentation
        - Statistical methods
        - Correlation preservation
        - Constraint enforcement
        """)
    
    with col2:
        st.markdown("""
        ### 🤖 AI-Powered
        - LLaMA reasoning
        - Policy generation
        - Safety review
        """)
    
    with col3:
        st.markdown("""
        ### ✅ Validated
        - Distribution tests
        - Drift detection
        - Performance validation
        """)
    
    st.markdown("---")
    
    st.markdown("## 🚀 Quick Start")
    
    st.markdown("""
    1. **Upload Data** - Upload your CSV file
    2. **Profile** - Analyze data characteristics
    3. **Configure** - Set augmentation preferences
    4. **Augment** - Generate synthetic data
    5. **Validate** - Check quality and safety
    6. **Report** - Download results and explanations
    """)
    
    st.info("👈 Use the sidebar to navigate")


def show_upload():
    """Upload data page"""
    
    st.markdown("## 📤 Upload Data")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="Upload your tabular dataset in CSV format"
    )
    
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            
            st.success(f"✅ Successfully loaded {len(df)} rows and {len(df.columns)} columns")
            
            # Show preview
            st.markdown("### 📋 Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Basic stats
            st.markdown("### 📊 Basic Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Rows", f"{len(df):,}")
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Missing Values", f"{df.isna().sum().sum():,}")
            with col4:
                st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
            
            # Column types
            st.markdown("### 🔍 Column Types")
            
            col_types = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str),
                'Non-Null': df.count(),
                'Unique': df.nunique()
            })
            
            st.dataframe(col_types, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")


def show_profile():
    """Profile data page"""
    
    st.markdown("## 🔍 Data Profiling")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first")
        return
    
    df = st.session_state.df
    
    # Configuration
    with st.expander("⚙️ Profiling Configuration", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            target_column = st.selectbox(
                "Target Column (for classification/regression)",
                options=[None] + list(df.columns),
                help="Select the target variable for supervised learning"
            )
        
        with col2:
            task_type = st.selectbox(
                "Task Type",
                options=['classification', 'regression'],
                help="Type of machine learning task"
            )
    
    if st.button("🔍 Run Profiling", type="primary"):
        with st.spinner("Analyzing data..."):
            # Initialize pipeline
            pipeline = AugmentixPipeline(random_state=42)
            
            # Run analysis
            analysis = pipeline.fit(df, target_column=target_column, task_type=task_type)
            
            st.session_state.pipeline = pipeline
            st.session_state.analysis = analysis
            
            st.success("✅ Profiling complete!")
    
    # Show analysis results
    if st.session_state.analysis:
        analysis = st.session_state.analysis
        
        st.markdown("---")
        st.markdown("### 📊 Schema Analysis")
        
        schema_df = pd.DataFrame([
            {
                'Column': name,
                'Type': info.get('type', 'unknown'),
                'Unique': info.get('unique_count', 0),
                'Missing %': f"{info.get('missing_ratio', 0)*100:.1f}%"
            }
            for name, info in analysis['schema'].items()
        ])
        
        st.dataframe(schema_df, use_container_width=True)
        
        st.markdown("### 🎯 Augmentation Policy")
        
        policy = analysis.get('policy', {})
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Strategy", policy.get('strategy', 'N/A'))
        with col2:
            st.metric("Intensity", f"{policy.get('intensity', 0):.2f}")
        with col3:
            st.metric("Target Ratio", f"{policy.get('target_ratio', 1.0):.2f}")
        
        st.markdown("**Rationale:**")
        st.info(policy.get('rationale', 'No rationale provided'))


def show_configure():
    """Configuration page"""
    
    st.markdown("## ⚙️ Augmentation Configuration")
    
    if st.session_state.analysis is None:
        st.warning("⚠️ Please run profiling first")
        return
    
    st.markdown("### 🎚️ Augmentation Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        balance_classes = st.checkbox(
            "Balance Classes",
            value=True,
            help="Oversample minority classes"
        )
        
        target_ratio = st.slider(
            "Target Class Ratio",
            min_value=0.5,
            max_value=1.0,
            value=0.8,
            step=0.1,
            help="Target minority/majority ratio"
        )
    
    with col2:
        intensity = st.slider(
            "Augmentation Intensity",
            min_value=0.0,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Controls the amount of noise/variation"
        )
        
        n_samples_pct = st.slider(
            "Additional Samples %",
            min_value=0,
            max_value=100,
            value=20,
            step=10,
            help="Percentage of additional samples to generate"
        )
    
    st.markdown("### 🔒 Protected Columns")
    
    protected_cols = st.multiselect(
        "Select columns to protect from augmentation",
        options=list(st.session_state.df.columns),
        help="These columns will not be modified"
    )
    
    # Save configuration
    if 'config' not in st.session_state:
        st.session_state.config = {}
    
    st.session_state.config = {
        'balance_classes': balance_classes,
        'target_ratio': target_ratio,
        'intensity': intensity,
        'n_samples_pct': n_samples_pct,
        'protected_columns': protected_cols
    }
    
    st.success("✅ Configuration saved")


def show_augment():
    """Augmentation page"""
    
    st.markdown("## 🚀 Data Augmentation")
    
    if st.session_state.pipeline is None:
        st.warning("⚠️ Please run profiling first")
        return
    
    config = st.session_state.config or {}
    
    st.markdown("### 📋 Configuration Summary")
    st.json(config)
    
    if st.button("🚀 Run Augmentation", type="primary"):
        with st.spinner("Augmenting data..."):
            try:
                pipeline = st.session_state.pipeline
                
                # Run augmentation
                augmented_df = pipeline.augment(
                    balance_classes=config.get('balance_classes', True)
                )
                
                st.session_state.augmented_df = augmented_df
                
                st.success(f"✅ Augmentation complete! Generated {len(augmented_df)} total samples")
                
                # Show comparison
                st.markdown("### 📊 Before vs After")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Original Samples", len(st.session_state.df))
                
                with col2:
                    increase = len(augmented_df) - len(st.session_state.df)
                    st.metric("Augmented Samples", len(augmented_df), delta=f"+{increase}")
                
                # Preview
                st.markdown("### 👀 Augmented Data Preview")
                st.dataframe(augmented_df.head(10), use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Augmentation failed: {str(e)}")


def show_validate():
    """Validation page"""
    
    st.markdown("## ✅ Validation & Quality Checks")
    
    if st.session_state.augmented_df is None:
        st.warning("⚠️ Please run augmentation first")
        return
    
    if st.button("🔍 Run Validation", type="primary"):
        with st.spinner("Validating..."):
            try:
                pipeline = st.session_state.pipeline
                
                # Run validation
                validation_results = pipeline.validate()
                
                st.session_state.validation = validation_results
                
                # Show results
                st.markdown("### 🎯 Safety Verdict")
                
                verdict = validation_results.get('safety_verdict', {})
                verdict_status = verdict.get('verdict', 'UNKNOWN')
                
                if verdict_status == 'SAFE':
                    st.markdown(f'<div class="success-box">✅ <strong>{verdict_status}</strong>: {verdict.get("message", "")}</div>', 
                               unsafe_allow_html=True)
                elif verdict_status == 'WARNING':
                    st.markdown(f'<div class="warning-box">⚠️ <strong>{verdict_status}</strong>: {verdict.get("message", "")}</div>', 
                               unsafe_allow_html=True)
                else:
                    st.error(f"❌ {verdict_status}: {verdict.get('message', '')}")
                
                # Distribution tests
                st.markdown("### 📊 Distribution Tests")
                
                dist_tests = validation_results.get('distribution_tests', {})
                
                if dist_tests.get('all_passed', False):
                    st.success("✅ All distribution tests passed")
                else:
                    st.warning("⚠️ Some distribution tests failed")
                
                # Drift detection
                st.markdown("### 🔄 Drift Detection")
                
                drift = validation_results.get('drift_detection', {})
                
                if drift.get('has_significant_drift', False):
                    st.warning(f"⚠️ Drift detected in: {', '.join(drift.get('drifted_columns', []))}")
                else:
                    st.success("✅ No significant drift detected")
                
            except Exception as e:
                st.error(f"❌ Validation failed: {str(e)}")


def show_report():
    """Report page"""
    
    st.markdown("## 📄 Augmentation Report")
    
    if st.session_state.pipeline is None:
        st.warning("⚠️ No pipeline to report on")
        return
    
    if st.button("📝 Generate Report"):
        with st.spinner("Generating report..."):
            pipeline = st.session_state.pipeline
            
            report = pipeline.generate_report()
            
            st.markdown(report)
            
            # Download buttons
            col1, col2 = st.columns(2)
            
            with col1:
                if st.session_state.augmented_df is not None:
                    csv = st.session_state.augmented_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Augmented Data (CSV)",
                        data=csv,
                        file_name="augmented_data.csv",
                        mime="text/csv"
                    )
            
            with col2:
                st.download_button(
                    label="📥 Download Report (Markdown)",
                    data=report,
                    file_name="augmentation_report.md",
                    mime="text/markdown"
                )


if __name__ == "__main__":
    main()
