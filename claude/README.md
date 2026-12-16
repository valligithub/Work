# MLNN diabetes study

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

## Layout
```
project/
├── code/
│   └── study_main.py
└── data/
    └── MLNN_assignment_data_2026A.xlsx
```

## Install
```
pip install -r requirements.txt
```
Needs matplotlib 3.7 or newer.

## Run
```
python study_main.py
```
It takes several minutes (one worker per model, 5-fold grid over weight options).

## What it does
1. Cleans the workbook: numbers written as words, units, quotes and comma
   decimals become numbers; `?`, `missing`, `N/A`, `None`, `null` and -999
   stay missing; outcome spellings become 0/1; the 8 exact duplicates are dropped (768 rows).
2. Makes two overlapping stratified partitions (77/23 and 65/35, seed 541).
3. Pipeline per fit: clinical zeros and ages outside 18-100 become missing,
   missing flags, 5 equal neighbours fill, standardise.
4. Random forest and XGBoost, plain and tuned (stratified 5-fold grid, picked on
   balanced accuracy then recall, class weights from fixed choices).
   20% of each training set is held out for the inner curves.

## Outputs (written next to code/)
- `plots/` - class balance, split violins, Kendall half map, glucose bands in
  pregnancy groups, and per split: inner curves (log loss from tree 1,
  balanced accuracy, recall), confusion matrices, feature importance.
- `results/test_scores.csv` - all scores for every model and split.
- `results/inner_curves.csv` - the curve values by tree or round.
- `results/mistakes_*.csv` - each test row with predictions and TP/FN/FP/TN labels.
- `results_summary.json` - split sizes, chosen settings, test scores, error-group medians.

## Settings you may want to change (top of study_main.py)
`SEED`, `SPLIT_TEST_SIZES`, `CURVE_SIZE`, `PLAIN_POS_WEIGHT`, `POS_WEIGHT_CHOICES`,
`RF_GRID`, `XGB_GRID`, `PREG_BINS`, `GLU_BINS`.