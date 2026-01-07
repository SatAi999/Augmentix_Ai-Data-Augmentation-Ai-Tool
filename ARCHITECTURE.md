# AUGMENTIX-AI Architecture

## System Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          AUGMENTIX-AI PLATFORM                           │
└──────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│                            USER INTERFACE LAYER                          │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────┐        ┌──────────────────┐                       │
│  │ Streamlit UI    │        │ Python API       │                       │
│  │ - Upload CSV    │        │ - Pipeline class │                       │
│  │ - Configure     │        │ - Module imports │                       │
│  │ - Visualize     │        │ - CLI scripts    │                       │
│  └─────────────────┘        └──────────────────┘                       │
│                                                                          │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                         ORCHESTRATION LAYER                              │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│                    ┌─────────────────────────┐                          │
│                    │   AugmentixPipeline     │                          │
│                    │   - fit()               │                          │
│                    │   - augment()           │                          │
│                    │   - validate()          │                          │
│                    │   - generate_report()   │                          │
│                    └───────────┬─────────────┘                          │
│                                │                                         │
└────────────────────────────────┼─────────────────────────────────────────┘
                                 │
                 ┌───────────────┼───────────────┐
                 │               │               │
                 ▼               ▼               ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│  PROFILING       │  │  AUGMENTATION    │  │  VALIDATION      │
│  LAYER           │  │  LAYER           │  │  LAYER           │
└──────────────────┘  └──────────────────┘  └──────────────────┘
```

## Component Architecture

### 1. Profiling Layer

```
┌─────────────────────────────────────────────────────────────┐
│                    PROFILING LAYER                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────┐  ┌──────────────────┐               │
│  │ SchemaDetector   │  │ DistributionAnalyzer │          │
│  │ - detect_schema()│  │ - fit_distribution() │          │
│  │ - profile_column()│ │ - test_fit()         │          │
│  └──────────────────┘  └──────────────────┘               │
│                                                             │
│  ┌──────────────────┐                                      │
│  │ CorrelationAnalyzer │                                   │
│  │ - detect_numeric_corr() │                               │
│  │ - detect_categorical_assoc() │                          │
│  │ - detect_numeric_categorical() │                        │
│  └──────────────────┘                                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Responsibilities:**
- Auto-detect column types (numeric, categorical, ID, date)
- Fit statistical distributions (normal, lognormal, poisson, etc.)
- Detect correlations (Pearson, Spearman, Cramér's V)
- Identify data patterns and anomalies

**Technologies:**
- scipy.stats for distribution fitting
- numpy for statistical computations
- pandas for data profiling

### 2. LLaMA Intelligence Layer (LangGraph)

```
┌─────────────────────────────────────────────────────────────┐
│              LLAMA INTELLIGENCE LAYER (LangGraph)           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│              ┌────────────────────────┐                     │
│              │ AgentOrchestrator      │                     │
│              │ (LangGraph StateGraph) │                     │
│              └───────┬────────────────┘                     │
│                      │                                      │
│     ┌────────────────┼────────────────┐                     │
│     │                │                │                     │
│     ▼                ▼                ▼                     │
│  ┌─────┐        ┌─────┐         ┌─────┐                    │
│  │Agent│        │Agent│         │Agent│                    │
│  │  1  │───────▶│  2  │────────▶│  3  │                    │
│  └─────┘        └─────┘         └─────┘                    │
│     │                │                │                     │
│     ▼                ▼                ▼                     │
│  Schema         Constraint        Policy                    │
│  Semantic       Generation        Reasoning                 │
│  Analysis                                                   │
│                                                             │
│     │                │                │                     │
│     └────────────────┼────────────────┘                     │
│                      │                                      │
│                      ▼                                      │
│          [Statistical Augmentation]                         │
│          [Pure Math - NO LLM Here]                          │
│                      │                                      │
│                      ▼                                      │
│              ┌─────────────┐                                │
│              │ Agent 4 & 5 │                                │
│              └─────────────┘                                │
│                      │                                      │
│          ┌───────────┴───────────┐                          │
│          ▼                       ▼                          │
│     Safety Review          Explanation                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Agent Workflow:**

1. **SchemaSemanticAnalyzer**
   - Input: Column profiles, sample data
   - Output: Semantic labels (ID, PII, amount, rate, etc.)
   - Reasoning: "age looks like demographic, credit_score is a risk metric"

2. **ConstraintGenerator**
   - Input: Schema semantics, domain knowledge
   - Output: Proposed constraints (ranges, ratios, dependencies)
   - Reasoning: "loan_amount should be <= 50% of income"

3. **PolicyReasoner**
   - Input: Task type, data characteristics, imbalance
   - Output: Augmentation strategy, intensity, target ratio
   - Reasoning: "Dataset is imbalanced (10% minority), recommend SMOTE with ratio=0.8"

4. **SafetyReviewer**
   - Input: Validation results, drift metrics, constraint violations
   - Output: SAFE/WARNING/REJECT verdict
   - Reasoning: "PSI < 0.1, no significant drift, constraints satisfied → SAFE"

5. **AugmentationExplainer**
   - Input: Operation logs, decisions
   - Output: Human-readable narrative
   - Reasoning: "Generated 50 samples using KDE to improve model confidence in low-income segments"

**State Machine:**

```python
# LangGraph workflow
workflow = StateGraph(AugmentationState)

workflow.add_node("semantic_analysis", semantic_agent)
workflow.add_node("constraint_generation", constraint_agent)
workflow.add_node("policy_reasoning", policy_agent)
workflow.add_node("safety_review", safety_agent)
workflow.add_node("explanation", explainer_agent)

workflow.set_entry_point("semantic_analysis")
workflow.add_edge("semantic_analysis", "constraint_generation")
workflow.add_edge("constraint_generation", "policy_reasoning")
# [Statistical augmentation happens here - outside LangGraph]
workflow.add_edge("policy_reasoning", "safety_review")
workflow.add_edge("safety_review", "explanation")
workflow.set_finish_point("explanation")
```

### 3. Augmentation Layer

```
┌─────────────────────────────────────────────────────────────┐
│                  AUGMENTATION LAYER                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────┐  ┌──────────────────┐               │
│  │ NumericAugmenter │  │ CategoricalAugmenter │           │
│  │ - gaussian_noise │  │ - probabilistic  │               │
│  │ - kde_sampling   │  │ - balanced       │               │
│  │ - bootstrap      │  │ - conditional    │               │
│  │ - interpolation  │  └──────────────────┘               │
│  └──────────────────┘                                      │
│                                                             │
│  ┌──────────────────┐  ┌──────────────────┐               │
│  │ ImbalanceHandler │  │ SyntheticGenerator │             │
│  │ - SMOTE          │  │ - Gaussian Copula│               │
│  │ - ADASYN         │  │ - VAE (future)   │               │
│  └──────────────────┘  └──────────────────┘               │
│                                                             │
│  ┌──────────────────┐                                      │
│  │ TimeSeriesAugmenter │                                   │
│  │ - window_warping │                                      │
│  │ - jittering      │                                      │
│  └──────────────────┘                                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Key Algorithms:**

- **Gaussian Noise**: `X_aug = X + N(0, intensity * std(X))`
- **KDE Sampling**: Kernel Density Estimation → sample from estimated PDF
- **SMOTE**: Synthetic Minority Over-sampling via k-NN interpolation
- **Gaussian Copula**: Model joint distribution preserving correlations

### 4. Constraint Layer

```
┌─────────────────────────────────────────────────────────────┐
│                   CONSTRAINT LAYER                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │             RuleEngine (AST-based)                   │  │
│  │  - add_range_rule(col, min, max)                     │  │
│  │  - add_ratio_rule(col1, col2, max_ratio)             │  │
│  │  - add_expression_rule("age >= 18 and age <= 100")   │  │
│  │  - evaluate(data) → boolean mask                     │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │          ConstraintValidator                          │  │
│  │  - validate(df) → violations report                   │  │
│  │  - filter_valid_data(df) → clean df                   │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Safety Features:**
- AST parsing prevents code injection
- Type checking ensures valid expressions
- Automatic filtering of constraint violations

### 5. Model Feedback Layer

```
┌─────────────────────────────────────────────────────────────┐
│                MODEL FEEDBACK LAYER                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        WeakSampleDetector                             │  │
│  │  1. Train RandomForest on original data              │  │
│  │  2. Compute prediction confidence                    │  │
│  │  3. Identify low-confidence regions                  │  │
│  │  4. Return weak samples for targeted augmentation    │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        ConfidenceAnalyzer                             │  │
│  │  - Analyze prediction uncertainty                     │  │
│  │  - Cluster weak samples                               │  │
│  │  - Guide augmentation strategy                        │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**ML-Guided Augmentation:**
1. Train initial model
2. Find samples where model is uncertain
3. Augment in those regions
4. Retrain and validate improvement

### 6. Validation Layer

```
┌─────────────────────────────────────────────────────────────┐
│                  VALIDATION LAYER                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        DistributionTester                             │  │
│  │  - Kolmogorov-Smirnov test                            │  │
│  │  - Chi-square test                                    │  │
│  │  - Wasserstein distance                               │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        DriftDetector                                  │  │
│  │  - Population Stability Index (PSI)                   │  │
│  │  - Mean/Std drift                                     │  │
│  │  - Correlation drift                                  │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        PerformanceValidator                           │  │
│  │  - Train/test on original vs augmented               │  │
│  │  - Compare metrics (accuracy, F1, RMSE)              │  │
│  │  - Ensure augmentation improves model                │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Statistical Tests:**

- **KS-test**: p-value > 0.05 → distributions match
- **PSI**: PSI < 0.1 → no drift, 0.1-0.2 → moderate, > 0.2 → significant
- **Wasserstein**: Distance measure between distributions

### 7. Explainability Layer

```
┌─────────────────────────────────────────────────────────────┐
│               EXPLAINABILITY LAYER                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        AugmentationLogger                             │  │
│  │  - Log every operation with timestamp                │  │
│  │  - Track decisions and parameters                    │  │
│  │  - Record validation results                         │  │
│  │  - Export to JSON                                    │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │        ExplanationBuilder                             │  │
│  │  - Convert logs to markdown report                   │  │
│  │  - Include LLaMA-generated narratives                │  │
│  │  - Visualize decision trees                          │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow

```
INPUT CSV
    │
    ▼
[Schema Detection] ──────┐
    │                    │
    ▼                    ▼
[Distribution Fitting]  [LLaMA Semantic Analysis]
    │                    │
    ▼                    ▼
[Correlation Analysis]  [Constraint Generation]
    │                    │
    └────────┬───────────┘
             ▼
    [Policy Reasoning (LLaMA)]
             │
             ▼
    [Augmentation Strategy]
             │
    ┌────────┼────────┐
    ▼        ▼        ▼
[Numeric] [Categorical] [Imbalance]
    │        │        │
    └────────┼────────┘
             ▼
    [Synthetic Data]
             │
             ▼
    [Constraint Validation]
             │
             ▼
    [Distribution Testing]
             │
             ▼
    [Drift Detection]
             │
             ▼
    [Safety Review (LLaMA)]
             │
             ▼
    [Explanation (LLaMA)]
             │
             ▼
OUTPUT CSV + REPORT
```

## Technology Stack

### Core
- **Python 3.8+**: Language
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **scipy**: Statistical distributions

### Machine Learning
- **scikit-learn**: ML models, SMOTE, validation
- **statsmodels**: Advanced statistics

### LLM Integration
- **LangGraph**: Multi-agent orchestration
- **LangChain**: LLM abstractions
- **Ollama/HuggingFace/OpenAI**: LLM providers

### UI
- **Streamlit**: Web interface
- **Plotly**: Interactive visualizations

### Configuration
- **PyYAML**: Configuration management
- **python-dotenv**: Environment variables

## Design Principles

1. **Separation of Concerns**
   - Statistical methods ≠ LLM reasoning
   - Each module has single responsibility

2. **Type Safety**
   - Dataclasses for structured data
   - Type hints throughout

3. **Testability**
   - Every module has test blocks
   - Modular, independent components

4. **Explainability**
   - Every decision logged
   - Human-readable outputs

5. **Production-Ready**
   - Error handling
   - Validation at every step
   - Comprehensive documentation

## Future Enhancements

1. **Advanced Synthesis**
   - VAE/GAN-based generation
   - Diffusion models

2. **Multi-Table Support**
   - Foreign key preservation
   - Referential integrity

3. **Time-Series**
   - Advanced warping algorithms
   - Seasonal pattern preservation

4. **Distributed Processing**
   - Dask for large datasets
   - Spark integration

5. **AutoML Integration**
   - Hyperparameter optimization
   - Model selection guidance
