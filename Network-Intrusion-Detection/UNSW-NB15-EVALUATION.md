# UNSW-NB15 model evaluation

Model bundle: `unsw_nb15_bundle.pkl`  
Training file: `UNSW_NB15_training-set.csv` (175,341 rows)  
Testing file: `UNSW_NB15_testing-set.csv` (82,332 rows)  
Features: 42 (excluding `id`, `label`, and `attack_cat`)  
Categorical features: `proto`, `service`, `state`  
Estimator: Random Forest (separate binary and attack-category classifiers)  
Training scikit-learn version: 1.8.0

## Binary detection results on the supplied test set

| Metric | Result |
|---|---:|
| Accuracy | 89.88% |
| Precision | 85.86% |
| Recall | 97.73% |
| F1-score | 91.41% |

Confusion matrix (actual rows: Normal, Attack; predicted columns: Normal, Attack):

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| Actual Normal | 29,703 | 7,297 |
| Actual Attack | 1,031 | 44,301 |

## Attack-category classification

- Accuracy: 67.54%
- Macro precision: 51.13%
- Macro recall: 63.16%
- Macro F1-score: 50.44%
- Weighted F1-score: 73.08%

The lower macro F1 reflects uneven category support, especially for rare classes such as Worms, Shellcode, and Backdoor. Use the per-class report when discussing category-level performance.

## Important notes

- These results were calculated on the supplied UNSW-NB15 testing file.
- The binary model predicts the `label` field (0 = Normal, 1 = Attack).
- The multiclass model predicts `attack_cat`.
- The supplied test labels are used only for evaluation, not for fitting the models.
- The Streamlit app loads this model bundle from the root of the public Hugging Face Space repository.
