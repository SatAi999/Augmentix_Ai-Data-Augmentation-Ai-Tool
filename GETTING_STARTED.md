# Getting Started with AUGMENTIX-AI

**Welcome to AUGMENTIX-AI!** This guide will get you up and running in minutes.

---

## 🚀 Installation (2 minutes)

### Step 1: Install Python Dependencies

```bash
cd augmentix_ai
pip install -r requirements.txt
```

This installs:
- Core: pandas, numpy, scipy, scikit-learn
- LLM: langgraph, langchain
- UI: streamlit, plotly
- Utils: pyyaml

### Step 2: (Optional) Configure LLM Provider

If you want to use LLaMA-powered reasoning, edit [config.yaml](config.yaml):

```yaml
llama:
  enabled: true
  provider: "ollama"  # or "huggingface", "openai"
  model: "llama2:7b"
```

For Ollama (recommended for local use):
```bash
# Install Ollama from https://ollama.ai
ollama pull llama2:7b
pip install ollama
```

---

## 🎯 Three Ways to Use AUGMENTIX-AI

### Option 1: Quick Start Script (Easiest)

Run the provided example:

```bash
python quick_start.py
```

This will:
1. Load the sample financial dataset
2. Profile the data automatically
3. Generate augmented samples
4. Validate quality and safety
5. Export results to `augmented_output.csv`

**Expected output:**
```
📤 Step 1: Loading sample data...
✅ Loaded 10 rows, 9 columns

🔍 Step 3: Profiling data...
✅ Profiling complete

🚀 Step 4: Augmenting data...
✅ Augmentation complete
   Original: 10 samples
   Augmented: 15 samples (+5)

✅ Step 5: Validating quality...
🎯 Safety Verdict: SAFE
   Distribution Tests: ✅ PASSED
   Drift Detection: ✅ NO DRIFT
```

---

### Option 2: Streamlit UI (Most Interactive)

Launch the professional web interface:

```bash
cd ui
streamlit run streamlit_app.py
```

Then open your browser to `http://localhost:8501`

**UI Workflow:**

1. **📤 Upload Data**
   - Click "Browse files"
   - Upload your CSV file
   - Review preview and statistics

2. **🔍 Profile**
   - Click "Run Profiling"
   - View auto-detected schema
   - See LLaMA-generated policy

3. **⚙️ Configure**
   - Adjust augmentation intensity
   - Set class balance preferences
   - Protect sensitive columns

4. **🚀 Augment**
   - Click "Run Augmentation"
   - See before/after comparison
   - Preview augmented samples

5. **✅ Validate**
   - Run validation tests
   - Check safety verdict
   - Review drift metrics

6. **📄 Report**
   - Generate comprehensive report
   - Download augmented CSV
   - Save markdown report

---

### Option 3: Python API (Most Flexible)

Use AUGMENTIX-AI in your own scripts:

```python
from pipeline import AugmentixPipeline
import pandas as pd

# 1. Load your data
df = pd.read_csv("your_data.csv")

# 2. Initialize pipeline
pipeline = AugmentixPipeline(random_state=42)

# 3. Analyze and get policy
analysis = pipeline.fit(
    df,
    target_column='your_target_column',
    task_type='classification'  # or 'regression'
)

print(f"Policy: {analysis['policy']}")

# 4. Augment with recommended strategy
augmented_df = pipeline.augment(
    balance_classes=True  # Set False if not classification
)

print(f"Generated {len(augmented_df)} samples from {len(df)} originals")

# 5. Validate quality
validation = pipeline.validate()
print(f"Safety: {validation['safety_verdict']['verdict']}")

# 6. Export if safe
if validation['safety_verdict']['verdict'] == 'SAFE':
    pipeline.export_data("augmented_output.csv")
    print("Report:", pipeline.generate_report())
```

---

## 📊 Use Your Own Data

### Prepare Your CSV

Your CSV should:
- Have a header row with column names
- Contain numeric and/or categorical features
- Include a target column (for supervised learning)

Example:
```csv
age,income,city,purchased
25,50000,NYC,0
30,75000,LA,1
...
```

### Run with Your Data

```python
from pipeline import AugmentixPipeline
import pandas as pd

df = pd.read_csv("my_data.csv")

pipeline = AugmentixPipeline()
analysis = pipeline.fit(df, target_column='purchased', task_type='classification')
augmented = pipeline.augment()
validation = pipeline.validate()

# Check results
print(validation['safety_verdict'])
```

---

## 🔧 Customization

### 1. Add Custom Constraints

```python
from constraints.rule_engine import RuleEngine

engine = RuleEngine()

# Range constraints
engine.add_range_rule('age', min_value=18, max_value=100)
engine.add_range_rule('income', min_value=0, max_value=1000000)

# Ratio constraints
engine.add_ratio_rule('loan_amount', 'income', max_ratio=0.5)

# Custom expression
engine.add_expression_rule("age >= 18 and credit_score >= 300")

# Use in pipeline
pipeline = AugmentixPipeline(constraint_engine=engine)
```

### 2. Choose Augmentation Methods

```python
from augmentation.numeric_augmenter import NumericAugmenter

augmenter = NumericAugmenter()

# Try different methods
df_gaussian = augmenter.augment_gaussian_noise(df, columns=['age'], intensity=0.1)
df_kde = augmenter.augment_kde(df, columns=['income'], n_samples=100)
df_bootstrap = augmenter.augment_bootstrap(df, columns=['age', 'income'], n_samples=50)
```

### 3. Handle Imbalanced Data

```python
from augmentation.imbalance_handler import ImbalanceHandler

handler = ImbalanceHandler()

# Balance with SMOTE
balanced_df = handler.balance_dataset(
    df,
    target_col='default',
    strategy='smote',
    target_ratio=0.8  # Minority will be 80% of majority
)
```

---

## 🧪 Testing

Run the test suite to verify everything works:

```bash
python test_suite.py
```

Expected output:
```
Testing Profiler...
✅ Profiler tests passed

Testing Constraints...
✅ Constraints tests passed

...

Test Results: 6 passed, 0 failed
🎉 All tests passed!
```

---

## 📚 Learning Resources

### Documentation
- **[README.md](README.md)**: Complete feature overview
- **[ARCHITECTURE.md](ARCHITECTURE.md)**: System design
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)**: Project status

### Code Examples
Each module includes test blocks - check the `if __name__ == "__main__"` sections:
- [schema_detector.py](profiler/schema_detector.py)
- [numeric_augmenter.py](augmentation/numeric_augmenter.py)
- [imbalance_handler.py](augmentation/imbalance_handler.py)

---

## 🐛 Troubleshooting

### Issue: Import errors

**Solution**: Make sure you're in the `augmentix_ai/` directory:
```bash
cd augmentix_ai
python quick_start.py
```

### Issue: LLaMA not working

**Solution**: LLaMA is optional. To use it:
1. Install provider: `pip install ollama` (or `transformers`, `openai`)
2. Set `llama.enabled: true` in `config.yaml`
3. Ensure model is available

The system works fine without LLaMA - it just won't generate natural language explanations.

### Issue: Streamlit errors

**Solution**: Ensure dependencies are installed:
```bash
pip install streamlit plotly
cd ui
streamlit run streamlit_app.py
```

### Issue: "No module named 'profiler'"

**Solution**: Python can't find the modules. Either:
- Run from `augmentix_ai/` directory, or
- Add to PYTHONPATH: `export PYTHONPATH="${PYTHONPATH}:/path/to/augmentix_ai"`

---

## 💡 Common Workflows

### Workflow 1: Balance Imbalanced Dataset

```python
from pipeline import AugmentixPipeline
import pandas as pd

df = pd.read_csv("imbalanced_data.csv")

pipeline = AugmentixPipeline()
pipeline.fit(df, target_column='fraud', task_type='classification')
balanced_df = pipeline.augment(balance_classes=True)

# Check class distribution
print("Before:", df['fraud'].value_counts())
print("After:", balanced_df['fraud'].value_counts())
```

### Workflow 2: Increase Dataset Size

```python
pipeline = AugmentixPipeline()
pipeline.fit(df)

# Generate 50% more samples
augmented_df = pipeline.augment(n_samples=int(len(df) * 0.5))
```

### Workflow 3: Validate Existing Augmentation

```python
from validation.distribution_tests import DistributionTester
from validation.drift_metrics import DriftDetector

original_df = pd.read_csv("original.csv")
augmented_df = pd.read_csv("augmented.csv")

# Test distributions
tester = DistributionTester()
for col in original_df.columns:
    result = tester.test_numeric_column(original_df[col], augmented_df[col], col)
    print(f"{col}: KS p-value = {result['ks_test']['p_value']:.3f}")

# Check drift
detector = DriftDetector()
drift = detector.detect_drift(original_df, augmented_df)
print(f"Drifted columns: {[k for k, v in drift.items() if v['has_drift']]}")
```

---

## 🎓 Next Steps

1. ✅ Run `quick_start.py` to see it in action
2. 📊 Try the Streamlit UI with your own data
3. 🔧 Customize constraints for your domain
4. 📚 Read the architecture documentation
5. 🚀 Deploy to production!

---

## 🤝 Need Help?

- **Documentation**: See [README.md](README.md)
- **Architecture**: See [ARCHITECTURE.md](ARCHITECTURE.md)
- **Examples**: Check module test blocks
- **Issues**: Check troubleshooting section above

---

**Happy Augmenting! 🎉**

AUGMENTIX-AI is designed to be powerful yet easy to use. Start with the quick start, then explore the UI and API at your own pace.
