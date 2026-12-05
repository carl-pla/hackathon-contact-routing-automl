"""Test-angepasste Validierung ("matched"): Die Beziehung Train->Test (wie stark Test-Zeilen mit Train-Zeilen auf SKU-nahen Schlüsseln überlappen)
wird nur aus den FEATURES (keine Test-Labels) gemessen und in der CV nachgebaut. So bekommt man einen Score, der zum echten Test passt,
statt einer Spanne zwischen Zufalls-CV (zu optimistisch) und strenger Gruppen-CV (zu pessimistisch).
Idee: Ein Anteil w der Validierungszeilen stammt aus komplett zurückgehaltenen Gruppen (Schlüssel), der Rest zufällig. w = 1 - overlap_test / overlap_zufall."""
import itertools
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

def _codes(df, cols):
    c = np.zeros(len(df), dtype=np.int64)
    for col in cols: c = c * 100003 + pd.factorize(df[col].astype(str))[0]
    return c

def _overlap(train_codes, val_codes): return float(np.isin(val_codes, np.unique(train_codes)).mean())

def find_key(tr, te, exclude=(), seed=0, max_combo=3, min_groups=50):
    """Sucht den Spaltenschlüssel, auf dem der echte Test am stärksten von einem Zufallssplit abweicht."""
    pool = [c for c in te.columns if c not in exclude and 3 <= tr[c].nunique() <= 1500][:24]
    rs = np.random.RandomState(seed); idx = rs.permutation(len(tr)); n = int(.8 * len(tr)); a, b = tr.iloc[idx[:n]], tr.iloc[idx[n:]]
    found = []
    for r in range(1, max_combo + 1):
        for cols in itertools.combinations(pool, r):
            ca = _codes(pd.concat([tr, te]), cols); ctr, cte = ca[:len(tr)], ca[len(tr):]
            if len(np.unique(ctr)) < min_groups: continue
            ro = _overlap(ctr[idx[:n]], ctr[idx[n:]]); to = _overlap(ctr, cte)
            if ro > 0.3: found.append({"cols": list(cols), "random_overlap": ro, "test_overlap": to, "gap": ro - to})
    found.sort(key=lambda d: -d["gap"]); return found

def calibrate(tr, te, y, keys, n=5, seed=42, grid=np.linspace(0.1, 0.9, 17)):
    """Wählt Gruppen-Schlüssel (der mit größter Abweichung) und w so, dass die Overlap-Profile auf mehreren Schlüsseln zum echten Test passen (nur Features, keine Labels)."""
    top = keys[:5]; cod = {tuple(k["cols"]): _codes(pd.concat([tr, te]), k["cols"]) for k in top}; best = None
    for w in grid:
        folds = matched_folds(tr, y, top[0]["cols"], w, n, seed); err = 0.0
        for k in top:
            c = cod[tuple(k["cols"])]; m = np.mean([_overlap(c[:len(tr)][a], c[:len(tr)][b]) for a, b in folds]); err += (m - k["test_overlap"]) ** 2
        if best is None or err < best["err"]: best = {"w": float(w), "err": float(err), "key": top[0]["cols"], "probe_keys": [k["cols"] for k in top]}
    return best

def matched_folds(df, y, key_cols, w, n=5, seed=42):
    """n Folds; Anteil w der Zeilen wird gruppenweise (Schlüssel) auf Folds verteilt, der Rest stratifiziert zufällig."""
    rs = np.random.RandomState(seed); codes = _codes(df, key_cols); uniq = rs.permutation(np.unique(codes))
    sizes = pd.Series(codes).value_counts(); target = w * len(df); chosen, tot = [], 0
    for g in uniq:
        if tot >= target: break
        chosen.append(g); tot += sizes[g]
    is_grp = np.isin(codes, chosen); fold = np.full(len(df), -1)
    gi = np.where(is_grp)[0]
    if len(gi) >= n:
        for k, (_, v) in enumerate(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(gi, np.zeros(len(gi)), codes[gi])): fold[gi[v]] = k
    ri = np.where(~is_grp)[0]; ry = y[ri]
    cnt = np.bincount(ry); nn = int(max(2, min(n, cnt[cnt > 0].min()))) if cnt[cnt > 0].min() < n else n
    for k, (_, v) in enumerate(StratifiedKFold(n, shuffle=True, random_state=seed).split(ri, ry)): fold[ri[v]] = k % n
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n)]
