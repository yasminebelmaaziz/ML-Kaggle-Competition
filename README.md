## Overview
Antimicrobial resistance (AMR) is one of the greatest challenges in modern medicine. Through mutations of their genome, individuals of a bacterial species can gain mechanisms that make antibiotics ineffective, threatening our ability to treat even common infections. Understanding and predicting this resistance from genomic information is a crucial step toward developing better diagnostics and treatment strategies.

In particular, Escherichia coli is one of the most widely studied bacterial species worldwide thanks to its ease of manipulation. In spite of this, we are still not able to fully understand the mechanisms that make it resistant or not to certain antibiotics.

## Project

The goal of this project is to create a machine learning model which could classify genome into two categories: resistant or not resistant with the following characteristics:
- **Training samples**: 1,939
- **Features**: 1,000,000

## Requirements
```
pip install -r requirements.txt
```

## Usage

1. **Data Preparation**: Place `train.npz` and `test.npz` in the `data/` directory
2. **Execution**: Run the Jupyter notebook `final.ipynb`
3. **Results**: Predictions are saved in `results/submission_lgbm_0.5_dart.csv`

## Methodology

### 1. Data Preprocessing
- **Train-Test Split**: 80-20 split with stratification to maintain class distribution
- **Feature Selection**: Variance Threshold (0.05) to reduce features from 1,000,000 to 52,218
- **Class Imbalance Handling**: Random OverSampling to balance class distribution

### 2. Model
- **Algorithm**: LightGBM Classifier with DART boosting
- **Key Parameters**:
  - `n_estimators`: 800
  - `learning_rate`: 0.05
  - `max_depth`: 6
  - `num_leaves`: 63
  - `class_weight`: 'balanced'
  - `subsample` and `colsample_bytree`: 0.8

### 3. Evaluation
- **Primary Metric**: Macro F1-Score
- **Results**:
  - Train F1-score: 1.0000
  - Test F1-score: 0.8602




## Dependencies

- numpy
- pandas
- lightgbm
- scikit-learn
- imbalanced-learn


