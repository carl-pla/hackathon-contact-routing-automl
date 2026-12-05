"""Hebel 1 (XGBoost mit Subsampling/Parametern) und Hebel 2 (Schwellen für schwache Klassen), ehrlich getestet.
Drei unabhängige matched-Aufteilungen (w=0.6, Fold-Seeds 42/7/123). Übernommen wird nur, was auf ALLEN drei besser ist.
Schwellen werden per Cross-Fitting gelernt: für Fold k nur auf den OOF-Zeilen der anderen Folds optimiert. 0 LLM-Tokens.
Live: tail -f runs/boost2_live.log"""
import pathlib, time, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from automl.common import metrics, models, validation
from automl.common.autofeat import AutoFeat
from automl.common.monitor import Monitor

P = "../Case 3 hackathon-dataset-automl-retail 1/data/"
KEY = ["total_replenishment_qty", "sku_activation_date", "assortment_wave_id"]; W = 0.6; SPLITS = (42, 7, 123)
CACHE = pathlib.Path(".automl_cache/boost"); CACHE.mkdir(parents=True, exist_ok=True)
LOG = pathlib.Path("runs/boost2_live.log"); LOG.parent.mkdir(exist_ok=True)
VARIANTS = {   # name im Cache: (modell, params)
    "xgb_s0": ("xgb", {}), "lgbm_s0": ("lgbm", {}),
    "xgb_sub": ("xgb", {"subsample": 0.8, "colsample_bytree": 0.8}),
    "xgb_sub_slow": ("xgb", {"subsample": 0.8, "colsample_bytree": 0.8, "n_estimators": 600, "learning_rate": 0.05, "min_child_weight": 2}),
}
WEAK = ["CONTACT_02", "CONTACT_03", "CONTACT_08", "CONTACT_12", "CONTACT_14"]; GRID = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5]

def log(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"; print(line, flush=True)
    with LOG.open("a") as f: f.write(line + "\n")

def fit_scale(Pm, y, idx_w):
    """Coordinate Ascent: ein Faktor je schwacher Klasse, maximiert Macro-F1 auf den übergebenen Zeilen."""
    s = np.ones(Pm.shape[1])
    for _ in range(2):
        for c in idx_w:
            best = (f1_score(y, (Pm * s).argmax(1), average="macro"), s[c])
            for g in GRID:
                s2 = s.copy(); s2[c] = g; f = f1_score(y, (Pm * s2).argmax(1), average="macro")
                if f > best[0] + 1e-6: best = (f, g)
            s[c] = best[1]
    return s

def crossfit_scale(Pm, y, folds, idx_w):
    out = np.zeros(len(y), dtype=int); fac = []
    for a, b in folds:
        s = fit_scale(Pm[a], y[a], idx_w); out[b] = (Pm[b] * s).argmax(1); fac.append(s[idx_w].round(2).tolist())
    return out, fac

def main():
    LOG.write_text(""); t0 = time.time()
    tr = pd.read_csv(P + "train.csv", low_memory=False); te = pd.read_csv(P + "test_features.csv", low_memory=False)
    yr = tr.contact.astype(str).values; classes = np.array(sorted(set(yr))); y = np.searchsorted(classes, yr); k = len(classes)
    idx_w = [int(np.searchsorted(classes, c)) for c in WEAK]
    X = AutoFeat("contact", "assortment_wave_id", ["row_id"]).fit(tr, te).transform(tr); log(f"Features fertig: {X.shape[1]} Spalten")
    mon = Monitor("boost2", {"cv": f"matched w={W}", "fold_seeds": list(SPLITS), "variants": list(VARIANTS), "weak": WEAK})
    res = {}
    for fs in SPLITS:
        folds = validation.matched_folds(tr, y, KEY, W, 5, fs); oof = {}
        for v, (m, p) in VARIANTS.items():
            f = CACHE / f"{v}_f{fs}.npy"
            with mon.step(f"{v}_f{fs}") as e:
                e["cached"] = f.exists()
                if f.exists(): Pm = np.load(f); log(f"[Aufteilung {fs}] {v}: aus Cache")
                else:
                    Pm = np.zeros((len(tr), k)); tv = time.time()
                    for i, (a, b) in enumerate(folds):
                        Pm[b] = models.fit_proba(m, p, X.iloc[a], y[a], X.iloc[b], k)
                        log(f"[Aufteilung {fs}] {v}: Fold {i+1}/5  Fold-MacroF1={f1_score(y[b], Pm[b].argmax(1), average='macro'):.4f}  ({time.time()-tv:.0f}s)")
                    np.save(f, Pm)
            oof[v] = Pm; log(f"[Aufteilung {fs}] {v}: GESAMT Macro-F1={f1_score(y, Pm.argmax(1), average='macro'):.4f}")
        combos = {"xgb (aktuell)": oof["xgb_s0"], "lgbm": oof["lgbm_s0"], "blend xgb+lgbm": (oof["xgb_s0"] + oof["lgbm_s0"]) / 2,
                  "xgb_sub": oof["xgb_sub"], "xgb_sub_slow": oof["xgb_sub_slow"],
                  "blend sub+sub_slow+lgbm": (oof["xgb_sub"] + oof["xgb_sub_slow"] + oof["lgbm_s0"]) / 3}
        for n, Pm in combos.items():
            for thr in (False, True):
                if thr: pred, fac = crossfit_scale(Pm, y, folds, idx_w)
                else: pred = Pm.argmax(1)
                name = n + (" + Schwellen" if thr else "")
                sc, _ = metrics.score(yr, classes[pred]); res.setdefault(name, {})[fs] = sc
                log(f"[Aufteilung {fs}] {name:34s} Macro-F1={sc['macro_f1']:.4f}  BalAcc={sc['balanced_accuracy']:.4f}" + (f"  Faktoren je Fold {fac[0]}" if thr else ""))
    base = res["xgb (aktuell)"]
    log(f"\n{'Variante':36s}" + "".join(f"{'Aufteilung '+str(s):>15s}" for s in SPLITS) + f"{'Mittel':>9s}{'Δ Mittel':>10s}  überall besser?")
    for n, r in sorted(res.items(), key=lambda kv: -np.mean([kv[1][s]["macro_f1"] for s in SPLITS])):
        m = np.mean([r[s]["macro_f1"] for s in SPLITS]); mb = np.mean([base[s]["macro_f1"] for s in SPLITS])
        allb = all(r[s]["macro_f1"] > base[s]["macro_f1"] for s in SPLITS)
        log(f"{n:36s}" + "".join(f"{r[s]['macro_f1']:15.4f}" for s in SPLITS) + f"{m:9.4f}{m-mb:+10.4f}  {'JA' if allb else '-'}")
    log(f"Fertig nach {(time.time()-t0)/60:.1f} min")
    mon.finish({"results": {n: {str(s): v for s, v in r.items()} for n, r in res.items()}})

if __name__ == "__main__": main()
