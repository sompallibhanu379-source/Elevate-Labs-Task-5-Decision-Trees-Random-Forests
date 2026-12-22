# Task 5 · Decision trees and random forests

The random forest classified **48 of 61 test rows correctly**. The unrestricted tree learned every training label but got 45 test labels right. This exercise compares models on the supplied dataset. It has no clinical validation.

## Dataset and split

The PDF links to [John Smith's Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset). The original [heart.csv](heart.csv) is from a [Kaggle dataset mirror](https://github.com/vngak-ai/sit307-11.1HD-heart-stacking/blob/main/data/heart.csv), checked against a [second copy](https://github.com/dileep-lingamallu/Heart-Disease-Prediction-Dataset). Both copies have identical bytes.

- 1,025 rows, 13 inputs and one binary target. The script retains the original class codes 0 and 1.
- Removing 723 exact repeats before splitting leaves 302 distinct rows. This prevents identical examples from appearing in both sets. Distinct rows do not guarantee distinct people.
- The stratified split uses seed 42, with 241 training and 61 test rows. Nominal codes are one-hot encoded within each fold. No rows have blank values. The original numeric codes are retained without guessing what unusual codes mean.

## Classification results

| Model | Training accuracy after refit | Five-fold validation mean | Test accuracy | Correct |
|---|---:|---:|---:|---:|
| Unrestricted tree | 100% | 75.52% | 73.77% | 45/61 |
| Depth-2 tree | 80.08% | 78.84% | 68.85% | 42/61 |
| Random forest, 300 trees | 100% | 85.05% | 78.69% | 48/61 |

Depths 2 and 3 tied on the training folds. The simpler depth-2 tree won the tie. It reduced the training gap but scored lower on this test split. With just 61 test records, each label changes accuracy by about 1.64 percentage points.

![Depth sweep and permutation importance](comparison.png)

The unrestricted tree's perfect training score and lower validation score suggest overfitting. After fitting, shuffling each test input 40 times gave the largest mean accuracy drops for **thal** (5.82 percentage points), **ca** (3.73) and **slope** (2.17). These values describe the forest's reliance on recorded features. Small negative values can occur by chance. Importance estimates are noisy and do not establish medical causes.

## Read the tree

![Selected tree rendered with Graphviz](tree.svg)

The first question tests whether the chest pain code is zero. The indicator cp_0 is 1 when cp equals 0. Follow the left branch if cp_0 is at most 0.5. The pair in each box counts class 0 and class 1 rows. Lower Gini means a more uniform group. The [PNG](tree.png) is an alternative preview.

## Regression extension

The PDF also mentions regression. Using the same split, a separate exercise estimates maximum heart rate (thalach) from the other 12 inputs, excluding both thalach and target. The depth-3 tree had mean absolute error 14.44 and R² 0.364. The forest had slightly lower mean absolute error (14.19) and lower R² (0.326). These metrics emphasize different errors.

## Run in Cursor on macOS

Open the extracted folder. Use Python 3.12 or 3.13 in a new terminal.

```bash
python3 -m venv .venv &&
.venv/bin/python -m pip install -r requirements.txt &&
.venv/bin/python train.py &&
.venv/bin/python verify.py &&
open tree.png comparison.png
```

Graphviz rendered tree.svg from tree.dot. The original SVG is included. To regenerate it, install Graphviz with `brew install graphviz` if you use Homebrew. Without the dot command, the script still updates the PNG and model outputs.

[Validation folds](validation.csv) · [Test metrics](metrics.csv) · [Predictions](predictions.csv) · [Feature importance](importance.csv) · [Regression results](regression.csv) · [Eight interview answers](Interview.md)
