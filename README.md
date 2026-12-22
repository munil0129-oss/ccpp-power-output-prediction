# Predicting Power Plant Output with Neural Networks

**Machine Learning (DS 301) · Individual final project · Sangyun · December 2026**

This project predicts the net hourly electrical output (MW) of a combined cycle power plant from four ambient
readings. It reproduces **Tüfekci (2014)** and extends it with a tuned neural network and K-Means operating-regime
analysis.

| | |
|---|---|
| **Paper** | P. Tüfekci, *Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods*, International Journal of Electrical Power & Energy Systems 60 (2014) 126–140. [doi:10.1016/j.ijepes.2014.02.027](https://doi.org/10.1016/j.ijepes.2014.02.027) |
| **Dataset** | [UCI Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant): 9,568 hourly records (2006–2011), 4 features + target |
| **Algorithms** | Neural networks (MLP: scikit-learn and TensorFlow/Keras), K-Means clustering, plus linear regression and bagged regression trees as baselines |

## Results at a glance

**Reproduction (paper's 5×2-fold cross-validation, mean over 10 folds)**

| Model | RMSE (MW) | MAE (MW) |
|---|---|---|
| Bagging + regression tree (paper's best model) | **3.70** | **2.69** |
| MLP, 100 ReLU neurons (Adam) | 4.14 | 3.20 |
| MLP, WEKA defaults: 2 sigmoid neurons (paper's network) | 4.27 | 3.33 |
| Linear regression | 4.56 | 3.63 |
| Paper, Bagging + REPTree (reported) | 3.787 | 2.818 |

The paper's ranking is reproduced: bagged trees are the most accurate.

**Contributions (held-out test set, 60/20/20 split, test used once)**

| Model | Test RMSE (MW) | Change |
|---|---|---|
| Bagging + regression tree (paper's best) | **3.72** | |
| **Tuned Keras MLP, 5-network average** | **3.92** | −8.6% vs the paper's MLP (4.29) |
| MLP, WEKA defaults (paper's network) | 4.29 | |
| **Regime-wise linear regression (K-Means, K = 2)** | **4.37** | −4.7% vs linear regression (4.59) |
| Linear regression | 4.59 | |

- Tuning the neural network clearly improves on the paper's MLP, but **does not beat bagged trees**. This honest negative result is discussed in notebook 03.
- K-Means finds two operating regimes (cool / warm season) from weather alone. One linear model per regime is more accurate and shows that each extra °C costs 2.15 MW in the cool season but only 1.41 MW in the warm season.

![Test results](results/figures/final_test_rmse.png)

## Repository structure

```
├── data/
│   ├── Folds5x2_pp.xlsx           # dataset (5 shuffled copies of the same 9,568 rows)
│   └── README.md                  # source, licence note and download instructions
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb        # EDA, data quality, physics of each feature, preprocessing decisions
│   ├── 02_reproduce_tufekci2014.ipynb    # paper reproduction: 5×2-fold CV, 5 models, 15 feature subsets
│   └── 03_contributions_mlp_kmeans.ipynb # tuned Keras MLP, K-Means regimes, interpretation, final test
├── src/
│   └── ccpp.py                    # shared loading, splitting and scoring code
├── results/
│   ├── figures/                   # all figures used in the report and slides (PNG)
│   └── tables/                    # all result tables (CSV)
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone <this repository>
cd <repository folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                                         # then run the notebooks in order: 01 → 02 → 03
```

Approximate run times on a 2-core laptop CPU: notebook 01 under 1 minute, notebook 02 about 2–3 minutes,
notebook 03 about 25–30 minutes (most of it is the neural-network tuning). Random seeds are fixed. Neural-network
results can still differ in the last decimal across machines and TensorFlow versions.

## Method summary

1. **EDA (01):** no missing values, 41 duplicate rows, bimodal temperature / vacuum / output (two seasons).
   Temperature (r = −0.95) and exhaust vacuum (r = −0.87) dominate output, as gas- and steam-turbine physics predicts.
2. **Reproduction (02):** the paper's 5×2-fold cross-validation on the five provided shuffles, with linear
   regression, the paper's MLP configuration (WEKA defaults), a regression tree and bagged trees, plus all 15 feature
   subsets.
3. **Contributions (03):** duplicates removed, 60/20/20 train/validation/test split, scalers fitted on training data only.
   - Keras MLP tuned one setting at a time on the validation set (layers, learning rate, batch size, dropout; 2 seeds each), early stopping, 5-network averaging.
   - K-Means on the standardised weather inputs (K chosen with elbow, Silhouette and Davies–Bouldin), then one linear regression per regime.
   - Permutation importance and partial dependence to check that the network's behaviour is physically sensible.

## Deviations from the paper

- scikit-learn / TensorFlow instead of WEKA.
- CART regression tree (`min_samples_leaf = 2`) instead of REPTree, which has no Python implementation.
- The paper's MLP is assumed to use WEKA's default settings. It is trained with mini-batches of 16 instead of
  per-row updates, which gives the same accuracy (checked on fold 1) and is much faster.
- Only 5 of the paper's 15 methods are reproduced: the course-relevant families plus the paper's best model.

## Acknowledgements

- Dataset: P. Tüfekci and H. Kaya, UCI Machine Learning Repository.
- AI assistance: Claude (Anthropic) was used for project planning and for help writing the code and text. Every
  reported number comes from running the notebooks in this repository.
- Libraries: NumPy, pandas, scikit-learn, TensorFlow/Keras, matplotlib, seaborn.
