"""Datensatz-agnostische, deterministische Feature-Erkennung und -Erzeugung für tabulare Daten (0 LLM-Tokens).
fit() lernt nur Struktur (Spaltentypen, Vokabulare) auf Train, transform() wendet sie an => reproduzierbar, leakage-frei."""
import itertools, json, re
import numpy as np, pandas as pd

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}")

class AutoFeat:
    def __init__(self, target, group=None, id_cols=(), max_date_pairs=40, group_aggs=True):
        self.target, self.group, self.id_cols, self.max_pairs, self.group_aggs = target, group, list(id_cols), max_date_pairs, group_aggs

    def fit(self, df, unlabeled=None):
        """unlabeled: optionale Test-Features; nur für labelfreie Zählungen (Gruppen-Aggregate) genutzt."""
        feats = [c for c in df.columns if c not in {self.target, self.group, *self.id_cols}]
        self.constant = [c for c in feats if df[c].nunique(dropna=True) <= 1]
        feats = [c for c in feats if c not in self.constant]
        self.dates = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c]) and df[c].dropna().astype(str).head(200).map(lambda s: bool(ISO.match(s))).mean() > .9]
        self.cats = [c for c in feats if c not in self.dates and not pd.api.types.is_numeric_dtype(df[c])]
        self.nums = [c for c in feats if c not in self.dates and c not in self.cats]
        miss = df[feats].isna().mean()
        self.na_flags = [c for c in feats if 0.001 < miss[c] < 0.999]
        # gleiche Vokabulare => Gleichheits-Flag (z. B. buying_office vs distribution_center)
        self.same_vocab = [(a, b) for a, b in itertools.combinations(self.cats, 2)
                           if len(set(df[a].dropna()) & set(df[b].dropna())) / max(1, min(df[a].nunique(), df[b].nunique())) > .8]
        # Datums-Paare: nur Paare mit Varianz im Abstand, begrenzt
        d = {c: self._days(df[c]) for c in self.dates}
        pairs = [(a, b, np.nanstd(d[a] - d[b])) for a, b in itertools.combinations(self.dates, 2)]
        pairs = [p for p in pairs if np.isfinite(p[2]) and p[2] > 0]
        self.pairs = [(a, b) for a, b, _ in sorted(pairs, key=lambda p: -p[2])[: self.max_pairs]]
        self.vocab = {c: pd.Categorical(df[c]).categories for c in self.cats}
        # Gruppen-Aggregate (labelfrei): Zeilen je Gruppe/hochkardinaler Kategorie und Paaren, Mengen relativ zur Gruppe
        self.agg_maps, self.agg_means = {}, {}
        if self.group_aggs:
            allx = pd.concat([df.drop(columns=[self.target], errors="ignore"), unlabeled], ignore_index=True) if unlabeled is not None else df
            hc = sorted([c for c in self.cats if allx[c].nunique() >= 20], key=lambda c: -allx[c].nunique())[:3]
            anchors = ([self.group] if self.group else []) + hc
            keys = [[a] for a in anchors] + [[a, b] for a, b in itertools.combinations(anchors[:3], 2)]
            for k in keys: self.agg_maps["|".join(k)] = self._key(allx, k).value_counts()
            if anchors:
                a0 = anchors[0]; self.agg_anchor = a0
                for c in [c for c in self.nums if allx[c].nunique() > 10][:4]: self.agg_means[c] = allx.groupby(a0)[c].mean()
                self.agg_nunique = {c: allx.groupby(a0)[c].nunique() for c in hc[:2] if c != a0}
        return self

    @staticmethod
    def _key(df, cols): return df[cols].astype(str).agg("|".join, axis=1) if len(cols) > 1 else df[cols[0]].astype(str)

    @staticmethod
    def _days(s):
        return (pd.to_datetime(s, errors="coerce") - pd.Timestamp("1970-01-01")).dt.days.astype(float)

    def transform(self, df):
        X = pd.DataFrame(index=df.index)
        for c in self.nums: X[c] = df[c].astype(float)
        d = {c: self._days(df[c]) for c in self.dates}
        for c in self.dates: X[c] = d[c]
        for a, b in self.pairs: X[f"d_{a}__{b}"] = d[a] - d[b]
        for c in self.na_flags: X[f"na_{c}"] = df[c].isna().astype(float)
        for a, b in self.same_vocab: X[f"eq_{a}__{b}"] = (df[a] == df[b]).astype(float)
        for k, vc in self.agg_maps.items(): X[f"cnt_{k}"] = self._key(df, k.split("|")).map(vc).astype(float).values
        for c, mean in self.agg_means.items():
            m = df[self.agg_anchor].map(mean).astype(float).values; X[f"rel_{c}"] = df[c].astype(float).values / (m + 1e-9)
        for c, nu in getattr(self, "agg_nunique", {}).items(): X[f"nuniq_{c}"] = df[self.agg_anchor].map(nu).astype(float).values
        for c in self.cats:
            codes = self.vocab[c].get_indexer(df[c]).astype(float)
            codes[codes < 0] = np.nan; X[c] = codes
        return X

    def report(self):
        return {"constant": self.constant, "dates": self.dates, "cats": self.cats, "nums": self.nums,
                "na_flags": self.na_flags, "same_vocab": self.same_vocab, "date_pairs": len(self.pairs), "group_aggs": list(self.agg_maps)}
