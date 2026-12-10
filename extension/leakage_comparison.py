"""Leakage comparison: M0, the leakage control of Le et al. (2026), against further leakage-prevention methods,
for the RF of Le et al. (2026), CatBoost (best compromise) and TabPFN (best performance), on their split.

Every method uses the same split as M0: the train_test_split call of Le et al. (2026) on the full cohort, seeds 0-4, then
rows are removed (M1, M2, M4) or one input changed (M3, M6), so each result is compared with M0 on the same seed.
The code of Le et al. (2026) is imported and never edited.
"""
import argparse
import gc
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent.parent
REPO = PROJECT / "leap-early-prediction"
DATA_DIR = PROJECT / "Oulab"
CACHE = PROJECT / "extension_cache"
FEAT_CACHE = PROJECT / "extension_cache_leakage"
RESULTS = PROJECT / "extension_results"
PER_WINDOW = RESULTS / "leakage_per_window.csv"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from config import DEFAULT_RANDOM_STATE, DEFAULT_SEEDS, DEFAULT_TEST_SIZE, KEY_COLS  # noqa: E402
from data_load import load_oulad_data  # noqa: E402
from features import build_features, create_labels  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from train_eval import _build_models, _is_imbalanced  # noqa: E402

pd.set_option("mode.string_storage", "python")  # as in reproduction.ipynb, so features match the reproduction

WINDOWS = [7, 14, 21, 28, 35, 42, 49, 56]
CONTROL_DAYS = [7, 28, 56]
SEEDS = list(DEFAULT_SEEDS)
METHODS = ["M0", "M1", "M2", "M3", "M4", "M6_7", "M6_14"]
CONTROLS = ["C_leaky", "C_perm"]
DESCRIPTION = {
    "M0": "Cut-off truncation (strict protocol of Le et al., 2026)", "M1": "Eligible students only (not withdrawn by day t)",
    "M2": "Registered by day t", "M3": "No banked scores", "M4": "No student overlap (test)",
    "M6_7": "Marking delay 7 days", "M6_14": "Marking delay 14 days",
    "C_leaky": "Positive control: leaky_all of Le et al. (2026)", "C_perm": "Negative control: shuffled training labels"}
MODELS = ["rf", "catboost", "tabpfn"]
METRIC_COLS = ["roc_auc", "f1", "pr_auc", "brier", "precision_at_10", "recall_at_10", "precision_at_20", "recall_at_20"]
ROW_COLS = ["model", "method", "t_days", "seed", *METRIC_COLS, "n_train", "n_test", "n_test_dropped", "n_train_dropped",
            "train_seconds", "test_seconds"]
ROPE = 0.005

log = logging.getLogger("leakage")
_h = logging.StreamHandler(sys.stdout)
_h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
log.addHandler(_h)
log.setLevel(logging.INFO)
log.propagate = False

_raw = {}


def oulad():
    if not _raw:
        log.info("Loading OULAD from %s", DATA_DIR)
        data = load_oulad_data(DATA_DIR)
        _raw["data"], _raw["labels"] = data, create_labels(data["student_info"])
        reg = pd.read_csv(DATA_DIR / "studentRegistration.csv")
        for col in KEY_COLS:
            reg[col] = reg[col].astype(str)
        for col in ["date_registration", "date_unregistration"]:
            reg[col] = pd.to_numeric(reg[col], errors="coerce")  # "?" and blanks become unknown
        _raw["reg"] = reg.set_index(KEY_COLS)
    return _raw["data"], _raw["labels"], _raw["reg"]


def _build(t, method):
    data, labels, _ = oulad()
    if method == "C_leaky":
        return build_features(data, labels, t, protocol="leaky_all")
    if method == "M3":
        sa = data["student_assessment"]
        return build_features({**data, "student_assessment": sa[sa["is_banked"] != 1]}, labels, t, protocol="strict")
    if method.startswith("M6_"):
        delay = int(method.split("_")[1])
        sa = data["student_assessment"].copy()
        sa["date_submitted"] = sa["date_submitted"] + delay  # the mark becomes known `delay` days after submission
        shifted = build_features({**data, "student_assessment": sa}, labels, t, protocol="strict")
        X = features(t, "M0").copy()
        X["avg_score_t"] = shifted.loc[X.index, "avg_score_t"]  # only the score changes; counts and delays do not
        return X
    return build_features(data, labels, t, protocol="strict")


_feat = {}


def features(t, method):
    """Features for one day and method. M1, M2, M4 and C_perm use M0's features and change rows or labels."""
    key = (t, "M0" if method in {"M1", "M2", "M4", "C_perm"} else method)
    if key in _feat:
        return _feat[key]
    path = FEAT_CACHE / f"{key[1]}_t{t}.pkl"
    if path.exists():
        X = pd.read_pickle(path)
    else:
        start = time.perf_counter()
        X = _build(t, key[1])
        FEAT_CACHE.mkdir(exist_ok=True)
        X.to_pickle(path)
        log.info("t=%d %s: built features for %d enrolments in %.0fs", t, key[1], len(X), time.perf_counter() - start)
    if key[1] == "M0":
        cached = CACHE / f"X_t{t}.parquet"
        if cached.exists():  # M0 must be exactly the features behind Table 5.2
            pd.testing.assert_frame_equal(X, pd.read_parquet(cached), check_exact=True)
    _feat[key] = X
    return X


def labels_for(X):
    _, labels, _ = oulad()
    return labels.set_index(KEY_COLS).loc[X.index, "y"]


def keep_mask(method, index, t):
    _, _, reg = oulad()
    r = reg.reindex(index)
    if method == "M1":
        return ~(r["date_unregistration"] <= t).to_numpy()
    if method == "M2":
        return ~(r["date_registration"] > t).to_numpy()
    return np.ones(len(index), dtype=bool)


def make_model(name, y_train, tabpfn_context):
    if name == "rf":
        return _build_models(["rf"], y_train)["rf"]  # the RF of Le et al. (2026), unchanged
    if name == "catboost":  # same settings as the runtime benchmark (ldt-early-warning, commit eebb631)
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, loss_function="Logloss", eval_metric="AUC",
                                  verbose=False, thread_count=-1, random_seed=DEFAULT_RANDOM_STATE, allow_writing_files=False,
                                  **({"auto_class_weights": "Balanced"} if _is_imbalanced(y_train) else {}))
    if name == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        kwargs = {"device": "mps" if torch.backends.mps.is_available() else "cpu", "random_state": DEFAULT_RANDOM_STATE}
        if tabpfn_context:
            kwargs["inference_config"] = {"SUBSAMPLE_SAMPLES": tabpfn_context}
        return TabPFNClassifier(**kwargs)
    raise ValueError(name)


def one_run(name, method, t, seed, tabpfn_context):
    X0 = features(t, "M0")
    y = labels_for(X0)
    tr_idx, te_idx = train_test_split(X0.index, test_size=DEFAULT_TEST_SIZE, random_state=seed, stratify=y)
    X = features(t, method).loc[X0.index]
    keep_tr, keep_te = keep_mask(method, tr_idx, t), keep_mask(method, te_idx, t)
    if method == "M4":
        train_students = set(tr_idx.get_level_values("id_student"))
        keep_te = ~te_idx.get_level_values("id_student").isin(train_students)
    tr, te = tr_idx[keep_tr], te_idx[keep_te]
    X_train, X_test, y_train, y_test = X.loc[tr], X.loc[te], y.loc[tr], y.loc[te]
    if method == "C_perm":
        y_train = pd.Series(np.random.default_rng(1000 + seed).permutation(y_train.to_numpy()), index=y_train.index)
    model = make_model(name, y_train, tabpfn_context)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start
    assert list(model.classes_) == [0, 1]
    start = time.perf_counter()
    proba = np.asarray(model.predict_proba(X_test))[:, 1]
    test_seconds = time.perf_counter() - start
    metrics = compute_metrics(y_test.reset_index(drop=True), pd.Series(proba))
    return {"model": name, "method": method, "t_days": t, "seed": seed, **metrics, "n_train": len(tr),
            "n_test": len(te), "n_test_dropped": int((~keep_te).sum()), "n_train_dropped": int((~keep_tr).sum()),
            "train_seconds": train_seconds, "test_seconds": test_seconds}


def check_against_reference(row, tabpfn_context):
    """M0 must reproduce earlier results: the RF of Le et al. (2026) exactly, CatBoost and TabPFN to within MPS rounding."""
    if row["method"] != "M0":
        return
    if row["model"] == "rf":
        ref = pd.read_csv(REPO / "outputs" / "results_metrics_per_window.csv")
        ref = ref[(ref["model"] == "rf") & (ref["t_days"] == row["t_days"]) & (ref["seed"] == row["seed"])]
        limit, label = 1e-9, "the reproduction"
    elif row["model"] == "catboost":
        if not (RESULTS / "boosting_per_window.csv").exists():
            return
        ref = pd.read_csv(RESULTS / "boosting_per_window.csv")
        ref = ref[(ref["model"] == "catboost") & (ref["t_days"] == row["t_days"]) & (ref["seed"] == row["seed"])]
        limit, label = 1e-6, "Table 5.2"
    else:
        variant = "tabpfn_sub10k" if tabpfn_context == 10_000 else "tabpfn"
        if not (RESULTS / "tabpfn_per_window.csv").exists():
            return
        ref = pd.read_csv(RESULTS / "tabpfn_per_window.csv")
        ref = ref[(ref["model"] == variant) & (ref["t_days"] == row["t_days"]) & (ref["seed"] == row["seed"])]
        limit, label = 0.005, "Table 5.2"
    if ref.empty:
        return
    diff = max(abs(row[m] - float(ref.iloc[0][m])) for m in METRIC_COLS)
    message = f"{row['model']} M0 t={row['t_days']} seed={row['seed']}: largest difference from {label} {diff:.3g}"
    if row["model"] == "rf":  # the RF of Le et al. (2026) is deterministic: any difference means the split or features changed
        assert diff <= limit, message + ": stop and investigate"
    elif diff > limit:
        log.warning(message + " (above %.0e; check package versions)", limit)


def grid(models, methods, controls):
    out = []
    for name in models:
        for method in methods:
            out += [(name, method, t, s) for t in WINDOWS for s in SEEDS]
        for method in controls:
            out += [(name, method, t, s) for t in CONTROL_DAYS for s in SEEDS]
    return out


def summarise():
    pw = pd.read_csv(PER_WINDOW)
    pm = lambda s: f"{s.mean():.4f} ± {s.std():.4f}"
    summ = (pw.groupby(["model", "method", "t_days"])
            .agg(runs=("seed", "size"), roc_auc=("roc_auc", pm), brier=("brier", pm), pr_auc=("pr_auc", pm),
                 n_test=("n_test", "mean"), n_test_dropped=("n_test_dropped", "mean")).reset_index())
    summ["description"] = summ["method"].map(DESCRIPTION)
    summ.to_csv(RESULTS / "leakage_summary.csv", index=False)

    rows = []
    base = pw[pw["method"] == "M0"].set_index(["model", "t_days", "seed"])
    for (name, method, t), g in pw[pw["method"] != "M0"].groupby(["model", "method", "t_days"]):
        g = g.set_index("seed")
        seeds = [s for s in g.index if (name, t, s) in base.index]
        if len(seeds) < 2:
            continue
        d = np.array([g.loc[s, "roc_auc"] - base.loc[(name, t, s), "roc_auc"] for s in seeds])
        db = np.array([g.loc[s, "brier"] - base.loc[(name, t, s), "brier"] for s in seeds])
        k = len(d)
        ratio = float((g.loc[seeds, "n_test"] / g.loc[seeds, "n_train"]).mean())
        var = d.var(ddof=1)
        if var > 0:
            t_stat = d.mean() / np.sqrt((1 / k + ratio) * var)  # Nadeau and Bengio (2003) corrected resampled t-test
            p = 2 * stats.t.sf(abs(t_stat), df=k - 1)
            rho = ratio / (1 + ratio)  # test share of the data: correlation between overlapping splits
            post = stats.t(df=k - 1, loc=d.mean(), scale=np.sqrt((1 / k + rho / (1 - rho)) * var))  # Benavoli et al. (2017)
            p_lower, p_rope = post.cdf(-ROPE), post.cdf(ROPE) - post.cdf(-ROPE)
        else:
            t_stat, p = np.nan, np.nan
            p_lower = float(d.mean() < -ROPE)
            p_rope = float(abs(d.mean()) <= ROPE)
        rows.append({"model": name, "method": method, "description": DESCRIPTION[method], "t_days": t, "seeds": k,
                     "delta_roc_auc_mean": round(d.mean(), 4), "delta_roc_auc_sd": round(d.std(ddof=1), 4),
                     "delta_brier_mean": round(db.mean(), 4), "corrected_t": round(t_stat, 3), "p_value": round(p, 4),
                     "P(delta < -0.005)": round(p_lower, 3), "P(|delta| <= 0.005)": round(p_rope, 3),
                     "P(delta > 0.005)": round(1 - p_lower - p_rope, 3)})
    paired = pd.DataFrame(rows)
    paired.to_csv(RESULTS / "leakage_paired.csv", index=False)
    if len(paired):
        overview = paired.groupby(["model", "method"])["delta_roc_auc_mean"].mean().unstack("model").round(4)
        log.info("Mean change in ROC-AUC against M0 (negative = M0 was inflated by this leakage):\n%s", overview.to_string())
    log.info("Saved leakage_summary.csv and leakage_paired.csv in %s", RESULTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--controls", nargs="*", default=CONTROLS, choices=CONTROLS)
    parser.add_argument("--tabpfn-context", type=int, default=10_000,
                        help="rows of training data TabPFN uses as context (10000, as in Table 5.2's 10k row); 0 = all")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.summary_only:
        return summarise()
    RESULTS.mkdir(exist_ok=True)
    done = set()
    if PER_WINDOW.exists():
        old = pd.read_csv(PER_WINDOW)
        assert list(old.columns) == ROW_COLS, f"{PER_WINDOW.name} has unexpected columns"
        done = set(zip(old["model"], old["method"], old["t_days"].astype(int), old["seed"].astype(int)))
    todo = [g for g in grid(args.models, args.methods, args.controls) if g not in done]
    log.info("%d runs already saved, %d to do (TabPFN context: %s rows)", len(done), len(todo),
             args.tabpfn_context or "all")
    start_all = time.perf_counter()
    for i, (name, method, t, seed) in enumerate(todo, 1):
        row = one_run(name, method, t, seed, args.tabpfn_context or None)
        check_against_reference(row, args.tabpfn_context)
        pd.DataFrame([row], columns=ROW_COLS).to_csv(PER_WINDOW, mode="a", header=not PER_WINDOW.exists(), index=False)
        log.info("%d/%d %s %s t=%d seed=%d: ROC-AUC %.4f, Brier %.4f, test %d (dropped %d), %.0f min elapsed",
                 i, len(todo), name, method, t, seed, row["roc_auc"], row["brier"], row["n_test"], row["n_test_dropped"],
                 (time.perf_counter() - start_all) / 60)
        gc.collect()
    summarise()


if __name__ == "__main__":
    main()
