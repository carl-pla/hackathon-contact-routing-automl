import json, pathlib, numpy as np, pandas as pd, pytest
from automl.common.autofeat import AutoFeat
from automl.common import rules, metrics
from automl import pipeline
from automl.common.monitor import Monitor

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / "configs/case3_strat.json"))
for kk in ("train", "test"): CFG[kk] = str((ROOT / CFG[kk]).resolve())
CFG.update(subsample=4000, models=["hgb"], params={"hgb": {"max_iter": 30}}, mine_rules=False, folds=3)

def test_autofeat_detects_structure():
    tr = pd.read_csv(CFG["train"], low_memory=False).sample(3000, random_state=0)
    af = AutoFeat("contact", "assortment_wave_id", ["row_id"]).fit(tr); r = af.report()
    assert len(r["dates"]) == 8 and "onboarding_mode_code" in r["constant"]
    X = af.transform(tr); assert "row_id" not in X.columns and "contact" not in X.columns and "assortment_wave_id" not in X.columns
    assert X.shape[0] == 3000 and not np.isinf(X.to_numpy(dtype=float)).any()

def test_unseen_category_becomes_nan():
    tr = pd.read_csv(CFG["train"], low_memory=False).sample(2000, random_state=1)
    af = AutoFeat("contact", "assortment_wave_id", ["row_id"]).fit(tr)
    t2 = tr.head(5).copy(); t2["distributor_id"] = "DIST_NEW"
    assert af.transform(t2)["distributor_id"].isna().all()

def test_pipeline_format_and_determinism(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path)
    outs = []
    for _ in range(2):
        s = pipeline.run(dict(CFG), Monitor("t", CFG, mlflow_on=False)); outs.append(pd.read_csv(s["predictions"]))
    te = pd.read_csv(CFG["test"], low_memory=False)
    a = outs[0]; assert list(a.columns) == ["row_id", "contact"] and len(a) == len(te) and a.row_id.is_unique and set(a.row_id) == set(te.row_id)
    assert a.contact.str.match(r"^CONTACT_\d\d$").all()
    pd.testing.assert_frame_equal(outs[0], outs[1])   # gleicher Seed => identische Vorhersage

def test_leakage_check_group_cv(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path)
    s = pipeline.run({**CFG, "cv": "group", "cv_group_cols": None}, Monitor("t", CFG, mlflow_on=False))
    ev = [json.loads(l) for l in open(pathlib.Path(s["predictions"]).parent / "events.jsonl")]
    lk = [e for e in ev if e.get("name") == "leakage_check"][0]
    assert lk["group_overlap_cv"] == 0 and lk["id_in_features"] == []

def test_metrics_match_reference_formula():
    y = ["a", "a", "b", "b", "c"]; p = ["a", "b", "b", "b", "c"]
    m, per = metrics.score(y, p)
    assert abs(m["macro_f1"] - np.mean([2/3, 0.8, 1.0])) < 1e-6 and abs(m["accuracy"] - 0.8) < 1e-9

def test_rules_find_deterministic_pattern():
    X = pd.DataFrame({"f": np.r_[np.zeros(100), np.ones(100)], "n": np.random.RandomState(0).rand(200)})
    y = np.array(["A"] * 100 + ["B"] * 100); R = rules.mine_rules(X, y, ["A", "B"])
    assert R["B"]["precision"] == 1.0 and rules.apply_rule(R["B"], X).sum() == 100


def _toy(tmp_path, n=600):
    rs = np.random.RandomState(0); df = pd.DataFrame({"id": range(n), "a": rs.rand(n), "b": rs.randint(0, 5, n), "c": rs.choice(list("xyz"), n)})
    df["label"] = (df.a + (df.c == "x") * .5 > .8).astype(int); p = tmp_path / "toy.csv"; df.to_csv(p, index=False); return str(p)

def test_generic_dataset_without_group_or_test(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs")
    s = pipeline.run({"train": _toy(tmp_path), "target": "label", "id_cols": ["id"], "models": ["hgb"], "mine_rules": False}, Monitor("t", {}, mlflow_on=False))
    assert s["metrics"]["cv"]["macro_f1"] > 0.8 and s["predictions"] is None

def test_feedback_drop_feature_and_skip_model(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs"); mon = Monitor("t", {}, mlflow_on=False)
    (mon.dir / "feedback.jsonl").write_text(json.dumps({"action": "drop_feature", "name": "a"}) + "\n" + json.dumps({"action": "skip_model", "name": "et"}) + "\n")
    s = pipeline.run({"train": _toy(tmp_path), "target": "label", "id_cols": ["id"], "models": ["et", "hgb"], "mine_rules": False}, mon)
    assert s["models"] == ["hgb"] and s["human_interventions"] == 2
    assert s["metrics"]["cv"]["macro_f1"] < 0.97     # Feature "a" entfernt -> deutlich schlechter als mit a

def test_leakage_warning_on_id_like_feature(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs"); p = _toy(tmp_path)
    df = pd.read_csv(p); df["row_no"] = df["id"].astype(float); df["label"] = df["label"]; df.to_csv(p, index=False)
    s = pipeline.run({"train": p, "target": "label", "id_cols": [], "models": ["hgb"], "mine_rules": False}, Monitor("t", {}, mlflow_on=False))
    assert any(w["code"] == "id_like_feature" for w in s["warnings"])

def test_stop_feedback_ends_run(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs"); mon = Monitor("t", {}, mlflow_on=False)
    (mon.dir / "feedback.jsonl").write_text(json.dumps({"action": "stop"}) + "\n")
    s = pipeline.run({"train": _toy(tmp_path), "target": "label", "models": ["hgb"], "mine_rules": False}, mon)
    assert s["models"] == [] and any(w["code"] == "stopped_by_user" for w in s["warnings"])

def test_drop_feature_mid_run_reevaluates_earlier_models(tmp_path, monkeypatch):
    """Drop kommt erst nach dem ersten Modell: alle Modelle müssen am Ende ohne die Spalte bewertet sein."""
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs"); monkeypatch.setattr(pipeline, "CACHE", tmp_path / "cache")
    mon = Monitor("t", {}, mlflow_on=False); polls = {"n": 0}; orig = mon.poll_feedback
    def poll():
        polls["n"] += 1
        if polls["n"] == 2: (mon.dir / "feedback.jsonl").write_text(json.dumps({"action": "drop_feature", "name": "a"}) + "\n")
        return orig()
    mon.poll_feedback = poll
    s = pipeline.run({"train": _toy(tmp_path), "target": "label", "id_cols": ["id"], "models": ["et", "hgb"], "mine_rules": False}, mon)
    steps = [st["name"] for st in s["steps"]]
    assert s["dropped_features"] == ["a"] and "cv_et_ohne_a" in steps
    assert all(v < 0.97 for v in s["candidate_scores"].values())   # kein Kandidat mehr mit Feature "a" bewertet

def test_matched_fallback_reports_effective_cv(tmp_path, monkeypatch):
    from automl import report
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs"); monkeypatch.setattr(pipeline, "CACHE", tmp_path / "cache")
    p = _toy(tmp_path); df = pd.read_csv(p); te = tmp_path / "toy_test.csv"; df.sample(150, random_state=3).drop(columns="label").to_csv(te, index=False)
    cfg = {"train": p, "test": str(te), "target": "label", "id_cols": ["id"], "models": ["hgb"], "mine_rules": False, "cv": "matched"}
    s = pipeline.run(cfg, Monitor("pipeline", cfg, mlflow_on=False))
    assert s["cv_effective"] == "stratified" and report.table(tmp_path / "runs")["cv"].tolist() == ["stratified"]

def test_cli_detects_aborted_and_finished_runs(tmp_path, monkeypatch, capsys):
    from automl import cli
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs")
    mon = Monitor("t", {}, mlflow_on=False); (mon.dir / "pid").write_text("999999")   # Prozess existiert nicht
    assert cli._state(mon.dir) == "abgebrochen"
    with pytest.raises(SystemExit): cli.main(["feedback", "--stop"])
    mon.finish(); assert cli._state(mon.dir) == "fertig"
    with pytest.raises(SystemExit): cli.main(["feedback", "--drop-feature", "x"])
    assert not (mon.dir / "feedback.jsonl").exists()

def test_init_question_uses_exit_code_3(tmp_path, monkeypatch):
    from automl import cli
    p = tmp_path / "daten.csv"; pd.DataFrame({"x": [1, 2, 3], "abteilung": list("abc")}).to_csv(p, index=False); monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "--train", str(p)]) == 3

def test_new_test_file_is_not_served_from_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("automl.common.monitor.RUNS", tmp_path / "runs"); monkeypatch.setattr(pipeline, "CACHE", tmp_path / "cache")
    p = _toy(tmp_path); df = pd.read_csv(p); t1, t2 = tmp_path / "t1.csv", tmp_path / "t2.csv"
    df.head(50).drop(columns="label").to_csv(t1, index=False); df.tail(80).drop(columns="label").to_csv(t2, index=False)
    base = {"train": p, "target": "label", "id_cols": ["id"], "models": ["hgb"], "mine_rules": False}
    pipeline.run({**base, "test": str(t1)}, Monitor("t", {}, mlflow_on=False))
    s = pipeline.run({**base, "test": str(t2)}, Monitor("t", {}, mlflow_on=False))
    assert len(pd.read_csv(s["predictions"])) == 80
