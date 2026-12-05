"""Daten laden, Features (deterministisch, ohne Lernen auf Labels => leakage-frei), Gruppen-CV."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import os
PKG = Path(os.environ.get("AUTOML_CASE_DIR", Path.cwd().parent / "Case 3 hackathon-dataset-automl-retail 1"))
TARGET, GROUP = "contact", "assortment_wave_id"
DATES = ["catalog_approval_date", "compliance_check_date", "store_delivery_date", "agreement_start_date",
         "agreement_end_date", "sku_activation_date", "listing_effective_date", "wave_lock_date"]
SEED = 42


def load():
    kw = dict(low_memory=False)
    tr, te = pd.read_csv(PKG / "data/train.csv", **kw), pd.read_csv(PKG / "data/test_features.csv", **kw)
    tr[TARGET] = tr[TARGET].astype(object)  # numpy-Strings statt Arrow (catboost/sklearn-kompatibel)
    return tr, te


def profile(df):
    """Profiling: konstante Spalten, Missingness, Kardinalität."""
    nun = df.nunique(dropna=True)
    return {"near_constant": [c for c in df.columns if nun[c] <= 1],
            "high_missing": {c: round(float(df[c].isna().mean()), 3) for c in df.columns if df[c].isna().mean() > 0.05},
            "n_rows": len(df), "n_cols": df.shape[1]}


def make_features(df, drop=()):
    X = df.drop(columns=[c for c in ["row_id", TARGET, GROUP, *drop] if c in df.columns]).copy()
    d = {c: (pd.to_datetime(df[c], errors="coerce") - pd.Timestamp("1970-01-01")).dt.days.astype(float) for c in DATES}
    for c in DATES:
        X[c] = d[c]
    dl = d["store_delivery_date"]
    X["lead_compliance"] = dl - d["compliance_check_date"]
    X["lead_catalog"] = dl - d["catalog_approval_date"]
    X["lead_wavelock"] = dl - d["wave_lock_date"]
    X["agr_since_start"] = dl - d["agreement_start_date"]
    X["agr_until_end"] = d["agreement_end_date"] - dl
    X["agr_length"] = d["agreement_end_date"] - d["agreement_start_date"]
    X["in_agreement"] = ((dl >= d["agreement_start_date"]) & (dl <= d["agreement_end_date"])).astype(float)
    X["evergreen"] = (df["agreement_end_date"] == "2099-12-31").astype(float)
    X["sku_vs_listing"] = d["sku_activation_date"] - d["listing_effective_date"]
    X["office_eq_dc"] = (df["buying_office_id"] == df["distribution_center_id"]).astype(float)
    X["qty_ratio"] = df["total_replenishment_qty"] / df["wave_order_qty"].replace(0, np.nan)
    for c in ["distributor_hub_code", "is_cross_border_tariff", "compliance_check_date", "wave_lock_date", "safety_stock_qty",
              "agreement_start_date", "catalog_approval_date"]:
        X[f"na_{c}"] = df[c].isna().astype(float)
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return X, cats


def encode(X_tr, X_te, cats):
    """Ordinal-Kodierung, auf Train gefittet (unbekannt -> NaN)."""
    A, B = X_tr.copy(), X_te.copy()
    for c in cats:
        cat = pd.Categorical(A[c]).categories
        A[c] = pd.Categorical(A[c], categories=cat).codes.astype(float)
        B[c] = pd.Categorical(B[c], categories=cat).codes.astype(float)
        A[c] = A[c].replace(-1, np.nan); B[c] = B[c].replace(-1, np.nan)
    return A, B


def folds(df, n=5):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(df, df[TARGET], df[GROUP]))
