## Overview
Antimicrobial resistance (AMR) is becoming a huge challenge in modern medicine because bacteria keep evolving and developing genetic changes that make many antibiotics less effective. These changes come from mutations in their genomes, which makes treating infections harder and harder. That’s why being able to understand and predict whether a genome is resistant is an crucial step toward improving diagnostics and treatments.

In this project, we focus on Escherichia coli, one of the most studied bacteria in the world thanks to its ease of manipulation in laboratory settings. Even though a lot of research already exists, we still don’t fully understand which genomic features determine if a given E. coli strain is resistant or sensitive to antibiotics. That’s why this research motivates the use of computational approaches to analyze large genomic datasets.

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
3. **Results**: Predictions are saved in `results/submission_lgbm.csv`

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
  - `subsample`:0.8
  - `colsample_bytree`: 0.8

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


