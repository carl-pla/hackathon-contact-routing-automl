"""Mehr Performance, ehrlich getestet: Varianten auf matched-Folds (w=0.6) mit Seed 42 AUSWÄHLEN, auf Seed 7 BESTÄTIGEN.
Varianten: Seed-Bagging, XGBoost-Einstellungen, gewichtete Blends. 0 LLM-Tokens. OOF-Wahrscheinlichkeiten werden gecacht."""
import json, sys, pathlib, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from automl.common import metrics, models, validation
from automl.common.autofeat import AutoFeat
from automl.common.monitor import Monitor

P = "../Case 3 hackathon-dataset-automl-retail 1/data/"
KEY = ["total_replenishment_qty", "sku_activation_date", "assortment_wave_id"]; W = 0.6
CACHE = pathlib.Path(".automl_cache/boost"); CACHE.mkdir(parents=True, exist_ok=True)
VARIANTS = {   # name: (modell, params, modell-seed). Reduziert auf das Erfolgversprechende: XGBoost war bestes Modell.
    "xgb_s0": ("xgb", {}, 42), "xgb_s1": ("xgb", {}, 1), "xgb_s2": ("xgb", {}, 2),
    "lgbm_s0": ("lgbm", {}, 42),
}

def main(fold_seeds=(42, 7)):
    tr = pd.read_csv(P + "train.csv", low_memory=False); te = pd.read_csv(P + "test_features.csv", low_memory=False)
    yr = tr.contact.astype(str).values; classes = np.array(sorted(set(yr))); y = np.searchsorted(classes, yr); k = len(classes)
    X = AutoFeat("contact", "assortment_wave_id", ["row_id"]).fit(tr, te).transform(tr)
    mon = Monitor("boost_more", {"cv": f"matched w={W}", "fold_seeds": list(fold_seeds), "variants": list(VARIANTS)}); oof = {}
    for fs in fold_seeds:
        folds = validation.matched_folds(tr, y, KEY, W, 5, fs)
        for v, (m, p, s) in VARIANTS.items():
            f = CACHE / f"{v}_f{fs}.npy"
            with mon.step(f"{v}_f{fs}") as e:
                e["cached"] = f.exists()
                if f.exists(): Pm = np.load(f)
                else:
                    Pm = np.zeros((len(tr), k))
                    for i, (a, b) in enumerate(folds):
                        Pm[b] = models.fit_proba(m, p, X.iloc[a], y[a], X.iloc[b], k, seed=s)
                        fm = f1_score(y[b], Pm[b].argmax(1), average="macro")
                        print(f"  {v:8s} folds{fs:3d}  Fold {i+1}/5 fertig  Fold-MacroF1={fm:.4f}  ({mon.steps and '' or ''}{pd.Timestamp.now():%H:%M:%S})", flush=True)
                    np.save(f, Pm)
            oof[(v, fs)] = Pm
            print(f"{v:10s} folds{fs:3d} macroF1={f1_score(y, Pm.argmax(1), average='macro'):.4f}", flush=True)
    def combos(fs):
        o = lambda v: oof[(v, fs)]; xg = (o("xgb_s0") + o("xgb_s1") + o("xgb_s2")) / 3
        return {"xgb (aktuell)": o("xgb_s0"), "lgbm": o("lgbm_s0"), "blend 50/50": (o("xgb_s0") + o("lgbm_s0")) / 2,
                "xgb bag3": xg, "xgb bag3 + lgbm 50/50": (xg + o("lgbm_s0")) / 2, "xgb bag3 + lgbm 70/30": .7 * xg + .3 * o("lgbm_s0")}
    res = {}
    for fs in fold_seeds:
        for n, Pm in combos(fs).items():
            m, _ = metrics.score(yr, classes[Pm.argmax(1)]); res.setdefault(n, {})[fs] = m; mon.log_metrics(f"{n} | f{fs}", m)
    sel = max(res, key=lambda n: res[n][fold_seeds[0]]["macro_f1"])   # Auswahl NUR auf Seed 42
    print(f"\n{'Variante':22s}{'Auswahl (f42)':>14s}{'Bestätigung (f7)':>18s}{'BalAcc f7':>11s}")
    for n, r in sorted(res.items(), key=lambda kv: -kv[1][fold_seeds[0]]["macro_f1"]):
        print(f"{n:22s}{r[fold_seeds[0]]['macro_f1']:14.4f}{r[fold_seeds[1]]['macro_f1']:18.4f}{r[fold_seeds[1]]['balanced_accuracy']:11.4f}{'   <- gewählt' if n == sel else ''}")
    mon.finish({"selected": sel, "results": {n: {str(k): v for k, v in r.items()} for n, r in res.items()}})

if __name__ == "__main__": main()
