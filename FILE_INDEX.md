# AUGMENTIX-AI - File Index

Quick reference guide to all files in the project.

---

## 📖 Start Here

| File | Purpose | Read Time |
|------|---------|-----------|
| [README.md](README.md) | Complete project overview | 10 min |
| [GETTING_STARTED.md](GETTING_STARTED.md) | Quick start guide | 5 min |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Project status | 3 min |

---

## 🏃 Quick Start Files

| File | Purpose | Usage |
|------|---------|-------|
| [quick_start.py](quick_start.py) | Ready-to-run example | `python quick_start.py` |
| [test_suite.py](test_suite.py) | Automated tests | `python test_suite.py` |
| [config.yaml](config.yaml) | Configuration | Edit settings here |
| [requirements.txt](requirements.txt) | Dependencies | `pip install -r requirements.txt` |

---

## 📚 Documentation Files

| File | Content | Best For |
|------|---------|----------|
| [README.md](README.md) | User guide, features, examples | Understanding capabilities |
| [GETTING_STARTED.md](GETTING_STARTED.md) | Installation, tutorials | First-time users |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design, components | Developers, architects |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Completion status, metrics | Project overview |
| [STRUCTURE.txt](STRUCTURE.txt) | Visual file tree | Quick navigation |
| [LICENSE](LICENSE) | MIT License | Legal information |

---

## 🎯 Core Application Files

### Main Orchestrator

| File | Lines | Description |
|------|-------|-------------|
| [pipeline.py](pipeline.py) | 350+ | Main pipeline class - **START HERE FOR CODE** |

### Sample Data

| File | Description |
|------|-------------|
| [data/sample.csv](data/sample.csv) | 10-row financial dataset example |
| [data/schema.yaml](data/schema.yaml) | Schema configuration with constraints |

---

## 🔍 Module Index

### 1️⃣ Profiler Module (`profiler/`)

Automatic data profiling and analysis.

| File | Lines | Key Functions |
|------|-------|---------------|
| [schema_detector.py](profiler/schema_detector.py) | 400+ | `detect_schema()`, `profile_column()` |
| [distribution_analyzer.py](profiler/distribution_analyzer.py) | 450+ | `fit_distributions()`, `test_fit()` |
| [correlation_analyzer.py](profiler/correlation_analyzer.py) | 400+ | `detect_numeric_correlations()`, `detect_categorical_associations()` |

**Use when:** Need to understand data characteristics.

---

### 2️⃣ Constraints Module (`constraints/`)

Business rule enforcement and validation.

| File | Lines | Key Functions |
|------|-------|---------------|
| [rule_engine.py](constraints/rule_engine.py) | 350+ | `add_range_rule()`, `add_ratio_rule()`, `evaluate()` |
| [constraint_validator.py](constraints/constraint_validator.py) | 250+ | `validate()`, `filter_valid_data()` |

**Use when:** Need to enforce domain-specific constraints.

---

### 3️⃣ Augmentation Module (`augmentation/`)

Data generation and synthesis.

| File | Lines | Key Functions |
|------|-------|---------------|
| [numeric_augmenter.py](augmentation/numeric_augmenter.py) | 350+ | `augment_gaussian_noise()`, `augment_kde()`, `augment_bootstrap()` |
| [categorical_augmenter.py](augmentation/categorical_augmenter.py) | 300+ | `augment_probabilistic()`, `augment_balanced()` |
| [imbalance_handler.py](augmentation/imbalance_handler.py) | 300+ | `balance_dataset()`, `smote()`, `adasyn()` |
| [time_series_augmenter.py](augmentation/time_series_augmenter.py) | 250+ | `window_warping()`, `jittering()` |
| [synthetic_generator.py](augmentation/synthetic_generator.py) | 300+ | `generate_synthetic()` (Gaussian Copula) |

**Use when:** Need to generate synthetic data.

---

### 4️⃣ Model Feedback Module (`model_feedback/`)

ML-guided augmentation targeting.

| File | Lines | Key Functions |
|------|-------|---------------|
| [weak_sample_detector.py](model_feedback/weak_sample_detector.py) | 300+ | `detect_weak_samples()`, `train_detector()` |
| [confidence_analyzer.py](model_feedback/confidence_analyzer.py) | 250+ | `analyze_confidence()`, `cluster_weak_regions()` |

**Use when:** Want to improve model in specific regions.

---

### 5️⃣ Validation Module (`validation/`)

Quality assurance and statistical testing.

| File | Lines | Key Functions |
|------|-------|---------------|
| [distribution_tests.py](validation/distribution_tests.py) | 350+ | `test_numeric_column()`, `test_categorical_column()` |
| [drift_metrics.py](validation/drift_metrics.py) | 300+ | `detect_drift()`, `compute_psi()` |
| [performance_validator.py](validation/performance_validator.py) | 300+ | `validate_performance()`, `compare_models()` |

**Use when:** Need to verify augmentation quality.

---

### 6️⃣ Explainability Module (`explainability/`)

Logging and reporting.

| File | Lines | Key Functions |
|------|-------|---------------|
| [augmentation_logger.py](explainability/augmentation_logger.py) | 250+ | `log_event()`, `get_logs()`, `export_logs()` |
| [explanation_builder.py](explainability/explanation_builder.py) | 300+ | `build_operation_summary()`, `generate_markdown_report()` |

**Use when:** Need transparency and audit trails.

---

### 7️⃣ LLaMA Intelligence Module (`llama_intelligence/`) ⭐

LangGraph-orchestrated AI agents for reasoning.

| File | Lines | Agent Purpose |
|------|-------|---------------|
| [agent_orchestrator.py](llama_intelligence/agent_orchestrator.py) | 400+ | **LangGraph workflow coordinator** |
| [schema_semantic_analyzer.py](llama_intelligence/schema_semantic_analyzer.py) | 350+ | Identifies semantic meaning of columns |
| [constraint_generator.py](llama_intelligence/constraint_generator.py) | 350+ | Proposes business rules |
| [policy_reasoner.py](llama_intelligence/policy_reasoner.py) | 400+ | Determines augmentation strategy |
| [augmentation_explainer.py](llama_intelligence/augmentation_explainer.py) | 350+ | Generates natural language explanations |
| [safety_reviewer.py](llama_intelligence/safety_reviewer.py) | 400+ | Reviews results and issues verdict |
| [nl_config_interpreter.py](llama_intelligence/nl_config_interpreter.py) | 300+ | Parses natural language configuration |

**Use when:** Need AI-powered reasoning and explanations.

**Note:** LLaMA agents are OPTIONAL. System works without them, but you lose natural language explanations.

---

### 8️⃣ UI Module (`ui/`)

Web interface.

| File | Lines | Description |
|------|-------|-------------|
| [streamlit_app.py](ui/streamlit_app.py) | 500+ | **Professional Streamlit dashboard** |

**Launch:** `cd ui && streamlit run streamlit_app.py`

**Features:**
- 📤 Upload CSV
- 🔍 Profile data
- ⚙️ Configure augmentation
- 🚀 Run augmentation
- ✅ Validate results
- 📄 Download report

---

## 🎯 Usage Patterns

### Pattern 1: Complete Workflow

```python
# Use: pipeline.py
from pipeline import AugmentixPipeline
pipeline = AugmentixPipeline()
pipeline.fit(df)
augmented = pipeline.augment()
validation = pipeline.validate()
```

**Files involved:** `pipeline.py` + all modules

---

### Pattern 2: Profile Data Only

```python
# Use: profiler/schema_detector.py
from profiler.schema_detector import SchemaDetector
detector = SchemaDetector()
schema = detector.detect_schema(df)
```

**Files involved:** `profiler/*`

---

### Pattern 3: Balance Dataset

```python
# Use: augmentation/imbalance_handler.py
from augmentation.imbalance_handler import ImbalanceHandler
handler = ImbalanceHandler()
balanced = handler.balance_dataset(df, target_col='target')
```

**Files involved:** `augmentation/imbalance_handler.py`

---

### Pattern 4: Validate Augmentation

```python
# Use: validation/*
from validation.distribution_tests import DistributionTester
from validation.drift_metrics import DriftDetector

tester = DistributionTester()
drift_detector = DriftDetector()
```

**Files involved:** `validation/*`

---

## 🔍 Finding What You Need

### "I want to..."

| Goal | File to Use | Function |
|------|-------------|----------|
| Run complete workflow | `pipeline.py` | `AugmentixPipeline` |
| Profile my data | `profiler/schema_detector.py` | `detect_schema()` |
| Generate synthetic samples | `augmentation/numeric_augmenter.py` | `augment_kde()` |
| Balance classes | `augmentation/imbalance_handler.py` | `balance_dataset()` |
| Add constraints | `constraints/rule_engine.py` | `add_range_rule()` |
| Test distributions | `validation/distribution_tests.py` | `test_numeric_column()` |
| Check for drift | `validation/drift_metrics.py` | `detect_drift()` |
| Get explanations | `llama_intelligence/agent_orchestrator.py` | `run_workflow()` |
| Use web UI | `ui/streamlit_app.py` | Launch Streamlit |

---

## 📊 File Complexity Guide

### Beginner-Friendly ⭐

- [quick_start.py](quick_start.py)
- [config.yaml](config.yaml)
- [data/sample.csv](data/sample.csv)

### Intermediate ⭐⭐

- [pipeline.py](pipeline.py)
- [augmentation/imbalance_handler.py](augmentation/imbalance_handler.py)
- [constraints/constraint_validator.py](constraints/constraint_validator.py)

### Advanced ⭐⭐⭐

- [profiler/distribution_analyzer.py](profiler/distribution_analyzer.py)
- [augmentation/synthetic_generator.py](augmentation/synthetic_generator.py)
- [validation/drift_metrics.py](validation/drift_metrics.py)
- [llama_intelligence/agent_orchestrator.py](llama_intelligence/agent_orchestrator.py)

---

## 🧪 Testing Files

| File | Tests |
|------|-------|
| [test_suite.py](test_suite.py) | Comprehensive test suite |
| Each module's `if __name__ == "__main__"` block | Module-specific tests |

---

## ⚙️ Configuration Files

| File | Purpose |
|------|---------|
| [config.yaml](config.yaml) | System configuration |
| [requirements.txt](requirements.txt) | Python dependencies |
| [.gitignore](.gitignore) | Git ignore rules |

---

## 📈 Recommended Reading Order

### For Users:
1. [README.md](README.md) - Overview
2. [GETTING_STARTED.md](GETTING_STARTED.md) - Quick start
3. [quick_start.py](quick_start.py) - Example code
4. [ui/streamlit_app.py](ui/streamlit_app.py) - UI exploration

### For Developers:
1. [ARCHITECTURE.md](ARCHITECTURE.md) - System design
2. [pipeline.py](pipeline.py) - Main orchestrator
3. [profiler/schema_detector.py](profiler/schema_detector.py) - Profiling example
4. [llama_intelligence/agent_orchestrator.py](llama_intelligence/agent_orchestrator.py) - LangGraph agents
5. Individual modules as needed

### For Project Managers:
1. [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Status
2. [README.md](README.md) - Features
3. [STRUCTURE.txt](STRUCTURE.txt) - File overview

---

## 🎓 Learning Path

### Week 1: Basics
- Read [GETTING_STARTED.md](GETTING_STARTED.md)
- Run [quick_start.py](quick_start.py)
- Explore UI: [streamlit_app.py](ui/streamlit_app.py)

### Week 2: Core Modules
- Study [pipeline.py](pipeline.py)
- Explore [augmentation/](augmentation/) modules
- Review [validation/](validation/) modules

### Week 3: Advanced Features
- Understand [llama_intelligence/](llama_intelligence/) agents
- Read [ARCHITECTURE.md](ARCHITECTURE.md)
- Customize for your use case

---

**Total Files:** ~42  
**Total Documentation:** ~3,000 lines  
**Total Code:** ~8,500 lines  
**Status:** ✅ Complete & Production-Ready
