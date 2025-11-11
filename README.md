# AI Text Detection using RoBERTa & Advanced NLP Features

A machine learning project for distinguishing between human-written and AI-generated text, achieving **99.68% AUC**.

**Task**: Binary classification to identify whether text is human-written (0) or AI-generated (1)

## Key Results

- **Mean Cross-Validation AUC**: **0.9968 ± 0.0015** (99.68%)
- Consistent performance across all 5 folds with minimal variance
- Production-ready model with robust evaluation methodology

## Technical Approach

### 1. Deep Learning Architecture

**RoBERTa-large Fine-tuning**
- Fine-tuned pre-trained RoBERTa-large using HuggingFace Transformers
- 5-fold stratified cross-validation for robust training
- Out-of-fold (OOF) predictions to prevent overfitting
- Ensemble averaging across all 5 models for final predictions

### 2. Advanced Feature Engineering

Engineered domain-specific NLP features that capture the linguistic differences between human and AI writing:

**Perplexity & Burstiness Analysis**
- **Perplexity**: Calculated using DistilGPT-2 to measure text 
- **Burstiness**: Measures variation in sentence-level perplexity

**Linguistic Complexity Features** (via spaCy)
- Maximum syntactic depth
- Average dependency distance
- Subordinate clause count
- Passive voice detection

**Readability Metrics**
- Flesch Reading Ease Score (normalized)

### 3. Machine Learning Pipeline

```
Data Loading → Feature Engineering → Feature Scaling → Model Training → Validation → Ensemble
```

- **Scaling**: StandardScaler and RobustScaler for different feature distributions
- **Cross-validation**: Stratified K-Fold to maintain class balance

## Tech Stack

**Deep Learning & NLP**
- PyTorch
- HuggingFace Transformers (RoBERTa, DistilGPT-2)
- spaCy (linguistic analysis)
- textstat (readability metrics)

**Machine Learning**
- scikit-learn (preprocessing, metrics, cross-validation)
- pandas, numpy (data manipulation)

**Experiment Tracking**
- MLflow (model management and tracking)

**Visualization**
- matplotlib, seaborn

---

**Author**: Student ID e1121317 | BT4012 Fraud Analytics Kaggle Competition 2
