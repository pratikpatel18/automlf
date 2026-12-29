import numpy as np
import pandas as pd
import pytest

from automl_forge.core.agents import splitter
from automl_forge.core.agents.splitter import (
    SplitError,
    apply_split,
    find_leakage_suspects,
    save_split,
    split,
)

rng = np.random.default_rng(11)
N = 1000


def frame(task="binary", **extra):
    if task == "regression":
        y = rng.normal(size=N)
    elif task == "multiclass":
        y = rng.choice(["a", "b", "c"], N, p=[0.6, 0.3, 0.1])
    else:
        y = rng.choice(["no", "yes"], N, p=[0.8, 0.2])
    return pd.DataFrame({"x": rng.normal(size=N), "g": rng.choice(list("pqr"), N), "y": y} | extra)


def test_stratified_within_one_percent_and_disjoint():
    df = frame()
    r = split(df, "y", "binary")
    train, test = df.loc[r.train_idx, "y"], df.loc[r.test_idx, "y"]
    overall = (df["y"] == "yes").mean()
    assert abs((train == "yes").mean() - overall) < 0.01
    assert abs((test == "yes").mean() - overall) < 0.01
    assert not set(r.train_idx) & set(r.test_idx) and len(r.train_idx) + len(r.test_idx) == N
    assert r.stratified and len(r.test_idx) == 200


def test_same_seed_same_split_different_seed_differs():
    df = frame()
    assert split(df, "y", "binary", seed=1).train_idx == split(df, "y", "binary", seed=1).train_idx
    assert split(df, "y", "binary", seed=1).train_idx != split(df, "y", "binary", seed=2).train_idx


def test_regression_is_shuffled_not_stratified():
    r = split(frame("regression"), "y", "regression", test_size=0.25)
    assert not r.stratified and len(r.test_idx) == 250
    assert r.audit[0].action == "split" and r.audit[0].decided_by == "system"
    assert r.audit[0].params == {"train": 750, "test": 250, "stratified": False, "seed": 42}


def test_v03_rare_class():
    df = frame()
    df.loc[df.index[:1], "y"] = "rare"
    with pytest.raises(SplitError, match="V-03"):
        split(df, "y", "multiclass")
    df = frame()
    df.loc[df.index[:6], "y"] = "rare"  # 6 rows: 5 train, 1 test... fewer than cv_folds in train
    with pytest.raises(SplitError, match="V-03"):
        split(df, "y", "multiclass", cv_folds=10)


def test_missing_target_column_and_non_unique_index():
    with pytest.raises(SplitError):
        split(frame(), "nope", "binary")
    with pytest.raises(SplitError, match="index"):
        split(pd.concat([frame(), frame()]), "y", "binary")


def test_apply_split_and_save(tmp_path):
    df = frame()
    r = split(df, "y", "binary")
    Xtr, Xte, ytr, yte = apply_split(df, "y", r)
    assert (
        list(Xtr.columns) == ["x", "g"]
        and len(Xtr) == len(ytr) == 800
        and len(Xte) == len(yte) == 200
    )
    import json

    saved = json.loads(save_split(r, tmp_path).read_text())
    assert saved["train"] == r.train_idx and saved["test"] == r.test_idx


# --- leakage suspects ---------------------------------------------------------------------------
def test_numeric_copy_of_target_is_a_suspect():
    df = frame("regression")
    df["leak"] = df["y"] * 2 + rng.normal(0, 0.001, N)
    found = find_leakage_suspects(df.drop(columns="y"), df["y"], "regression")
    assert [s["column"] for s in found] == ["leak"]


def test_single_feature_that_decides_the_target_is_a_suspect():
    df = frame()
    df["status"] = np.where(df["y"] == "yes", "closed", rng.choice(["open", "pending"], N))
    found = find_leakage_suspects(df.drop(columns="y"), df["y"], "binary")
    assert [s["column"] for s in found] == ["status"]


def test_no_false_positives_on_honest_features():
    df = frame()
    df["signal"] = (df["y"] == "yes") * 1.0 + rng.normal(0, 1.0, N)  # informative, not a leak
    assert find_leakage_suspects(df.drop(columns="y"), df["y"], "binary") == []


def test_extreme_imbalance_alone_is_not_a_leak():
    y = pd.Series(["no"] * 995 + ["yes"] * 5)
    X = pd.DataFrame({"x": rng.normal(size=1000)})
    assert find_leakage_suspects(X, y, "binary") == []


def test_drop_vs_warn():
    df = frame()
    df["leak"] = (df["y"] == "yes") * 1.0
    dropped = split(df, "y", "binary", leakage_action="drop")
    assert dropped.dropped == ["leak"] and not dropped.warnings
    entry = next(a for a in dropped.audit if a.action == "drop_column")
    assert entry.column == "leak" and entry.decided_by == "auto"  # `drop` is the default
    assert "leak" not in apply_split(df, "y", dropped)[0].columns
    kept = split(df, "y", "binary", leakage_action="warn")
    assert kept.dropped == [] and [w["code"] for w in kept.warnings] == ["W-05"]
    assert "leak" in apply_split(df, "y", kept)[0].columns


def test_all_features_leaking_is_an_error():
    df = pd.DataFrame({"a": rng.normal(size=N)})
    df["y"] = df["a"]
    with pytest.raises(SplitError, match="No feature"):
        split(df, "y", "regression")


def test_leakage_detection_sees_training_rows_only(monkeypatch):
    seen = {}
    real = splitter.find_leakage_suspects

    def spy(X_train, y_train, task_type, seed=42):
        seen["index"] = set(X_train.index)
        return real(X_train, y_train, task_type, seed)

    monkeypatch.setattr(splitter, "find_leakage_suspects", spy)
    df = frame()
    r = split(df, "y", "binary")
    assert seen["index"] == set(r.train_idx) and not seen["index"] & set(r.test_idx)


def test_split_never_mutates_input():
    df = frame()
    before = df.copy(deep=True)
    split(df, "y", "binary")
    pd.testing.assert_frame_equal(df, before)
