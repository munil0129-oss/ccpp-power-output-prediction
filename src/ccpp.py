"""Shared code for the CCPP final project.

Combined Cycle Power Plant dataset (UCI #294), paper: Tüfekci (2014).
Used by all notebooks so every experiment loads, splits and scores data the same way.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Folds5x2_pp.xlsx"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
FEATURE_NAMES = {
    "AT": "Ambient temperature (°C)",
    "V": "Exhaust vacuum (cm Hg)",
    "AP": "Ambient pressure (mbar)",
    "RH": "Relative humidity (%)",
    "PE": "Net electrical output (MW)",
}
SEED = 42


def load_sheets(path: Path = DATA_FILE) -> dict:
    """All five sheets. Each sheet = the same 9,568 rows in a different random order."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset from "
            "https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant "
            "and put Folds5x2_pp.xlsx in the data/ folder (see data/README.md).")
    return pd.read_excel(path, sheet_name=None)


def load_data(path: Path = DATA_FILE) -> pd.DataFrame:
    """The dataset as one table (Sheet1)."""
    return load_sheets(path)["Sheet1"]


def five_by_two_folds(sheets: dict):
    """Tüfekci's 5x2-fold cross-validation.

    For each of the 5 shuffled sheets: split it into two halves (4,784 rows each),
    train on one half and test on the other, then swap -> 10 train/test pairs.
    Yields (shuffle_no, fold_no, train_df, test_df).
    """
    for s, (_, df) in enumerate(sheets.items(), start=1):
        half = len(df) // 2
        a, b = df.iloc[:half], df.iloc[half:]
        yield s, 1, a, b
        yield s, 2, b, a


def train_val_test_split(df: pd.DataFrame, seed: int = SEED):
    """60 / 20 / 20 split for the contribution experiments.

    Exact duplicate rows are dropped first, so a row can't appear in both train and test.
    """
    df = df.drop_duplicates().reset_index(drop=True)
    train_val, test = train_test_split(df, test_size=0.20, random_state=seed)
    train, val = train_test_split(train_val, test_size=0.25, random_state=seed)   # 0.25 x 0.8 = 0.2
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def scores(y_true, y_pred) -> dict:
    """RMSE and MAE (MW, the paper's metrics) and R²."""
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


def save_table(df: pd.DataFrame, name: str):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv")


def save_figure(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
