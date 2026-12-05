"""Ablation der Preprocessing-Schritte unter test-angepasster Validierung (matched, w=0.6). 0 LLM-Tokens.
Jede Variante: gleiche Folds, gleiches Modell (LightGBM), Ergebnis + Laufzeit im Monitoring."""
import sys, time, numpy as np, pandas as pd
from automl.common import metrics, models, validation
from automl.common.autofeat import AutoFeat
from automl.common.monitor import Monitor

P = "../Case 3 hackathon-dataset-automl-retail 1/data/"
KEY = ["total_replenishment_qty", "sku_activation_date", "assortment_wave_id"]

def extra(df_all, base, kind, af):
    X = base.copy()
    cats = [c for c in af.cats] + ([af.group] if af.group else [])
    if "freq" in kind:
        for c in cats: X[f"freq_{c}"] = df_all[c].map(df_all[c].value_counts()).values[: len(X)] if len(df_all) != len(X) else df_all[c].map(df_all[c].value_counts()).values
    if "agg" in kind:
        for keys in (["assortment_wave_id"], ["distributor_id"], ["assortment_wave_id", "distributor_id"], ["distributor_id", "product_category_id"]):
            k = df_all[keys].astype(str).agg("|".join, axis=1); X["cnt_" + "_".join(keys)] = k.map(k.value_counts()).values
        X["wave_n_dist"] = df_all.groupby("assortment_wave_id").distributor_id.transform("nunique").values
        X["wave_mean_qty"] = df_all.groupby("assortment_wave_id").wave_order_qty.transform("mean").values
        X["qty_vs_wave"] = df_all.wave_order_qty.values / (X["wave_mean_qty"] + 1e-9)
    if "dateparts" in kind:
        for c in af.dates:
            d = pd.to_datetime(df_all[c], errors="coerce"); X[f"{c}_y"] = d.dt.year.values; X[f"{c}_m"] = d.dt.month.values; X[f"{c}_dow"] = d.dt.dayofweek.values
    if "fewpairs" in kind:
        keep = [c for c in X.columns if not c.startswith("d_") or "store_delivery_date" in c]; X = X[keep]
    return X

def dup_lookup(Xa, ya, Xb, P):
    """Exakte Feature-Duplikate: Label der identischen Train-Zeilen übernehmen (Mehrheit), sonst Modell."""
    ka = pd.util.hash_pandas_object(Xa.fillna(-999), index=False).values; kb = pd.util.hash_pandas_object(Xb.fillna(-999), index=False).values
    s = pd.DataFrame({"k": ka, "y": ya}).groupby("k").y.agg(lambda v: np.bincount(v).argmax())
    hit = pd.Series(kb).map(s); P = P.copy(); m = hit.notna().values
    P[m] = 0; P[np.where(m)[0], hit[m].astype(int).values] = 1; return P, int(m.sum())

def run(variants):
    tr = pd.read_csv(P + "train.csv", low_memory=False); te = pd.read_csv(P + "test_features.csv", low_memory=False)
    yr = tr.contact.astype(str).values; classes = np.array(sorted(set(yr))); y = np.searchsorted(classes, yr); k = len(classes)
    af = AutoFeat("contact", "assortment_wave_id", ["row_id"]).fit(tr); base = af.transform(tr)
    allf = pd.concat([tr.drop(columns=["contact"]), te], ignore_index=True)
    folds = validation.matched_folds(tr, y, KEY, 0.6, 5, 42)
    mon = Monitor("preproc_ablation", {"cv": "matched w=0.6", "model": "lgbm", "variants": variants}); res = {}
    for v in variants:
        parts = v.split("+"); wp = next((float(p[1:]) for p in parts if p.startswith("w")), 0.5)
        with mon.step(f"var_{v}") as e:
            X = extra(allf.iloc[: len(tr)].reset_index(drop=True), base, parts, af) if any(p in ("freq", "agg", "dateparts", "fewpairs") for p in parts) else base
            if "freq" in parts or "agg" in parts:   # Zählungen über Train+Test (labelfrei)
                Xall = extra(allf, pd.concat([base, af.transform(te)], ignore_index=True), parts, af); X = Xall.iloc[: len(tr)].reset_index(drop=True)
            Pm = np.zeros((len(tr), k)); hits = 0
            for a, b in folds:
                pb = models.fit_proba("lgbm", {"weight_power": wp}, X.iloc[a], y[a], X.iloc[b], k)
                if "dup" in parts: pb, h = dup_lookup(X.iloc[a], y[a], X.iloc[b], pb); hits += h
                Pm[b] = pb
            e["n_features"] = X.shape[1]; e["dup_hits"] = hits
        m, per = metrics.score(yr, classes[Pm.argmax(1)]); mon.log_metrics(f"cv_{v}", m, per); res[v] = (m["macro_f1"], m["balanced_accuracy"], X.shape[1], mon.steps[-1]["duration_s"])
        print(f"{v:32s} macroF1={m['macro_f1']:.4f} balAcc={m['balanced_accuracy']:.4f} feats={X.shape[1]:3d} {mon.steps[-1]['duration_s']:.0f}s", flush=True)
    mon.finish({"results": res}); return res

if __name__ == "__main__":
    run(sys.argv[1].split(",") if len(sys.argv) > 1 else ["base", "base+dup", "freq", "agg", "dateparts", "fewpairs", "base+w0.25", "base+w0.8"])
