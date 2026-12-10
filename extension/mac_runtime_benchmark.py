"""Mac runtime benchmark: training and test time, measured separately, for every model on the split of Le et al. (2026).

Uses the same features, split, models and settings as reproduction.ipynb and the Colab notebook
(colab_runtime_benchmark.ipynb), and times each run the same way as Colab: time.perf_counter() around
fit() for the training time and around predict_proba() for the test time, after a small warm-up fit
that loads each model's code first.

It only writes new files and changes nothing else:
    extension_results/mac_runtime_per_window.csv   one row per run, saved straight away
    extension_results/mac_hardware.json            this Mac's chip, cores, memory and package versions
Runs already in the CSV are skipped, so starting the script again resumes where it stopped.

Devices are the ones the Mac runs used before:
    RF, XGBoost, LightGBM, CatBoost, HistGradientBoosting  CPU (no Mac GPU support in these packages)
    TabTransformer, GRU, LSTM, BiLSTM                      CPU (as in reproduction.ipynb; the GPU (MPS) test
                                                           was not at least 25% faster for BiLSTM)
    TabPFN                                                 Mac GPU (MPS), only if asked for with --models

Usage, in the VS Code terminal, from the FYI folder, with the fyp environment:
    conda activate fyp
    nohup caffeinate -is python extension/mac_runtime_benchmark.py > extension_results/mac_runtime_run.log 2>&1 &
caffeinate keeps the Mac awake until the script ends. Follow progress with:
    tail -f extension_results/mac_runtime_run.log
"""
import argparse
import gc
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent.parent
REPO = PROJECT / "leap-early-prediction"
CACHE_DIR = PROJECT / "extension_cache"
RESULTS_DIR = PROJECT / "extension_results"
LDT_REPO = PROJECT / "sota_code" / "ldt-early-warning"
LDT_COMMIT = "eebb631addd079c84ac4317432abbb7fc60a6feb"
PER_WINDOW = RESULTS_DIR / "mac_runtime_per_window.csv"
HARDWARE = RESULTS_DIR / "mac_hardware.json"
for path in [REPO, PROJECT / "extension"]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if str(LDT_REPO) not in sys.path:
    sys.path.append(str(LDT_REPO))  # at the end, so the LEAP modules of Le et al. (2026) win any name clash

from config import DEFAULT_RANDOM_STATE, DEFAULT_SEEDS, DEFAULT_TEST_SIZE  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from train_eval import _build_models, _is_imbalanced  # noqa: E402

pd.set_option("mode.string_storage", "python")  # as in reproduction.ipynb, so the cache reads back as built
warnings.filterwarnings("ignore", message="enable_nested_tensor is True")

WINDOWS = [7, 14, 21, 28, 35, 42, 49, 56]
SEEDS = list(DEFAULT_SEEDS)
METRIC_COLS = ["roc_auc", "f1", "pr_auc", "brier", "precision_at_10", "recall_at_10", "precision_at_20", "recall_at_20"]
ROW_COLS = ["t_days", "seed", "model", "variant", "device", *METRIC_COLS, "train_seconds", "test_seconds",
            "n_train", "n_test"]
SEQ_CHANNELS = ["clicks", "active_days", "unique_resources"]
DEFAULT_MODELS = ["rf", "xgboost", "lightgbm", "catboost", "hgb", "gru", "lstm", "bilstm", "tabtransformer"]
ALL_MODELS = DEFAULT_MODELS + ["tabpfn_sub10k", "tabpfn", "gbdt"]
MODEL_DEVICE = {"rf": "cpu", "xgboost": "cpu", "lightgbm": "cpu", "catboost": "cpu", "hgb": "cpu",
                "tabtransformer": "cpu", "gru": "cpu", "lstm": "cpu", "bilstm": "cpu",
                "tabpfn": "mps", "tabpfn_sub10k": "mps", "gbdt": "cpu"}

log = logging.getLogger("mac_runtime")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
log.addHandler(handler)
log.setLevel(logging.INFO)

_xy, _seq = {}, {}


def get_xy(t):
    if t not in _xy:
        X_df = pd.read_parquet(CACHE_DIR / f"X_t{t}.parquet")
        y = pd.read_parquet(CACHE_DIR / f"y_t{t}.parquet")["y"]
        assert X_df.index.equals(y.index), f"t={t}: features and labels are not in the same row order"
        _xy[t] = (X_df, y)
    return _xy[t]


def get_split(t, seed):
    """The split of Le et al. (2026): the same call as train_eval.run_benchmark, on the same row order."""
    X_df, y = get_xy(t)
    return train_test_split(X_df, y, test_size=DEFAULT_TEST_SIZE, random_state=seed, stratify=y)


def get_sequences(t):
    """Weekly sequences [students, steps, 3] at day t, in X_df row order, from the cache."""
    if t not in _seq:
        frame = pd.read_parquet(CACHE_DIR / f"seq_t{t}.parquet")
        X_df, _ = get_xy(t)
        assert frame.index.equals(X_df.index), f"t={t}: cached sequences are not in X_df row order"
        seq = frame.to_numpy().reshape(len(frame), -1, len(SEQ_CHANNELS))
        assert np.array_equal(seq[:, :, 0].sum(axis=1), X_df["total_clicks_t"].to_numpy()), f"t={t}: clicks differ"
        _seq[t] = seq
    return _seq[t]


class Plain:
    """A scikit-learn style model. The row positions are ignored."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, rows):
        self.estimator.fit(X, y)
        classes = list(getattr(self.estimator, "classes_", [0, 1]))
        assert classes == [0, 1], f"classes are {classes}, so column 1 would not be y = 1"
        return self

    def predict_proba(self, X, rows):
        return np.asarray(self.estimator.predict_proba(X))[:, 1]


class Sequence:
    """SeqClassifier on the weekly sequences of the same students, plus LEAP's 11 static features."""

    def __init__(self, arch, t, seed):
        from rnn_sc2r import SeqClassifier
        self.model = SeqClassifier(arch, seed=seed, device=MODEL_DEVICE[arch])
        self.t = t

    def fit(self, X, y, rows):
        self.model.fit(get_sequences(self.t)[rows], X.to_numpy(), y.to_numpy())
        return self

    def predict_proba(self, X, rows):
        return np.asarray(self.model.predict_proba(get_sequences(self.t)[rows], X.to_numpy()))[:, 1]


def boosting(name, y_train):
    """Hyperparameters from ldt-early-warning (commit eebb631); class weighting follows LEAP's rule."""
    weighted = _is_imbalanced(y_train)
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5, n_jobs=-1, random_state=DEFAULT_RANDOM_STATE,
            device="cpu", **({"scale_pos_weight": neg / pos} if weighted else {}))
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            verbose=-1, random_state=DEFAULT_RANDOM_STATE, **({"class_weight": "balanced"} if weighted else {}))
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6, loss_function="Logloss", eval_metric="AUC", verbose=False,
            thread_count=-1, random_seed=DEFAULT_RANDOM_STATE, allow_writing_files=False,
            **({"auto_class_weights": "Balanced"} if weighted else {}))
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, l2_regularization=0.1, random_state=DEFAULT_RANDOM_STATE,
            **({"class_weight": "balanced"} if weighted else {}))
    raise ValueError(name)


def make_model(name, t, seed, y_train):
    if name == "rf":
        return Plain(_build_models(["rf"], y_train)["rf"])  # the RF of Le et al. (2026), unchanged
    if name == "gbdt":
        return Plain(_build_models(["gbdt"], y_train)["gbdt"])
    if name in {"xgboost", "lightgbm", "catboost", "hgb"}:
        return Plain(boosting(name, y_train))
    if name in {"tabpfn", "tabpfn_sub10k"}:
        from tabpfn import TabPFNClassifier
        kwargs = {"device": MODEL_DEVICE[name], "random_state": DEFAULT_RANDOM_STATE}
        if name == "tabpfn_sub10k":
            kwargs["inference_config"] = {"SUBSAMPLE_SAMPLES": 10_000}
        return Plain(TabPFNClassifier(**kwargs))
    if name == "tabtransformer":
        from src.models.tab_transformer import TabTransformerClassifier
        return Plain(TabTransformerClassifier(random_state=DEFAULT_RANDOM_STATE, device=MODEL_DEVICE[name]))
    if name in {"gru", "lstm", "bilstm"}:
        return Sequence(name, t, seed)
    raise ValueError(name)


def sync(name):
    """Wait for the Mac GPU to finish before reading the clock, so its time is counted in the right phase."""
    if MODEL_DEVICE[name] == "mps":
        import torch
        torch.mps.synchronize()


def one_run(name, t, seed):
    """Fit and score one model on one split, timing training and testing separately, and save the row."""
    X_train, X_test, y_train, y_test = get_split(t, seed)
    index = get_xy(t)[0].index
    train_rows, test_rows = index.get_indexer(X_train.index), index.get_indexer(X_test.index)
    model = make_model(name, t, seed, y_train)
    start = time.perf_counter()
    model.fit(X_train, y_train, train_rows)
    sync(name)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    proba = model.predict_proba(X_test, test_rows)
    sync(name)
    test_seconds = time.perf_counter() - start
    metrics = compute_metrics(y_test.reset_index(drop=True), pd.Series(proba))
    row = {"t_days": t, "seed": seed, "model": "tabpfn" if name.startswith("tabpfn") else name, "variant": name,
           "device": MODEL_DEVICE[name], **metrics, "train_seconds": train_seconds, "test_seconds": test_seconds,
           "n_train": len(X_train), "n_test": len(X_test)}
    pd.DataFrame([row], columns=ROW_COLS).to_csv(PER_WINDOW, mode="a", header=not PER_WINDOW.exists(), index=False)
    del model
    gc.collect()
    return row


def warm_up(name):
    """A small fit and predict that loads the model's code (and, for TabPFN, its weights) before timing."""
    X_train, X_test, y_train, _ = get_split(7, 0)
    index = get_xy(7)[0].index
    model = make_model(name, 7, 0, y_train.iloc[:500])
    model.fit(X_train.iloc[:500], y_train.iloc[:500], index.get_indexer(X_train.index[:500]))
    model.predict_proba(X_test.iloc[:100], index.get_indexer(X_test.index[:100]))
    sync(name)
    del model
    gc.collect()


def load_done():
    if not PER_WINDOW.exists():
        return pd.DataFrame(columns=ROW_COLS)
    done = pd.read_csv(PER_WINDOW)
    assert list(done.columns) == ROW_COLS, f"{PER_WINDOW.name} has columns {list(done.columns)}"
    return done


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def record_hardware():
    # Versions come from the installed package metadata, not by importing the packages: importing XGBoost or
    # LightGBM loads Homebrew's OpenMP library, and the PyTorch models then crash in the same process.
    versions = {}
    for package, distribution in [("sklearn", "scikit-learn"), ("pandas", "pandas"), ("numpy", "numpy"),
                                  ("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("catboost", "catboost"),
                                  ("torch", "torch"), ("tabpfn", "tabpfn")]:
        try:
            versions[package] = version(distribution)
        except PackageNotFoundError:
            versions[package] = None
    memory = sysctl("hw.memsize")
    info = {
        "machine": platform.platform(), "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "physical_cores": sysctl("hw.physicalcpu"), "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "ram_gb": round(int(memory) / 1024 ** 3, 1) if memory else None,
        "python": platform.python_version(), "devices": MODEL_DEVICE, **versions,
    }
    HARDWARE.write_text(json.dumps(info, indent=2))
    log.info("Hardware: %s, %s performance + %s efficiency cores, %s GB RAM", info["chip"],
             info["performance_cores"], info["efficiency_cores"], info["ram_gb"])


def sanity_check():
    """The GBDT of Le et al. (2026) through this harness must equal the reproduced row, so the split and features are right."""
    X_train, X_test, y_train, y_test = get_split(7, 0)
    gbdt = _build_models(["gbdt"], y_train)["gbdt"].fit(X_train, y_train)
    mine = compute_metrics(y_test.reset_index(drop=True), pd.Series(gbdt.predict_proba(X_test)[:, 1]))
    reference = pd.read_csv(REPO / "outputs" / "results_metrics_per_window.csv")
    row = reference[(reference["model"] == "gbdt") & (reference["t_days"] == 7) & (reference["seed"] == 0)].iloc[0]
    worst = max(abs(mine[m] - float(row[m])) for m in METRIC_COLS)
    assert worst <= 1e-9, f"Sanity check failed (largest difference {worst:.3g}): the split or features differ."
    log.info("Sanity check passed: the GBDT of Le et al. (2026) matches the reproduction (largest difference %.3g)", worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=ALL_MODELS)
    parser.add_argument("--days", nargs="+", type=int, default=WINDOWS, help="for a quick test only")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="for a quick test only")
    args = parser.parse_args()

    if len(args.models) > 1:
        # One fresh process per model. XGBoost and LightGBM use Homebrew's OpenMP library and PyTorch bundles its
        # own; once XGBoost or LightGBM has run, the PyTorch models hang in the same process (seen on 2026-11-29).
        for name in args.models:
            subprocess.run([sys.executable, __file__, "--models", name, "--days", *map(str, args.days),
                            "--seeds", *map(str, args.seeds)], check=True)
        log.info("All done. Results in %s", PER_WINDOW)
        return

    if any(m in args.models for m in ["tabtransformer"]):
        head = subprocess.run(["git", "-C", str(LDT_REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        assert head == LDT_COMMIT, f"{LDT_REPO.name} is at {head}, expected {LDT_COMMIT}"
    record_hardware()
    sanity_check()

    grid = [(t, s) for t in args.days for s in args.seeds]
    for name in args.models:
        done = load_done()
        mine = done[done["variant"] == name]
        keys = set(zip(mine["t_days"].astype(int), mine["seed"].astype(int)))
        todo = [(t, s) for t, s in grid if (t, s) not in keys]
        if not todo:
            log.info("[%s] all %d runs already saved", name, len(grid))
            continue
        warm_up(name)
        start = time.perf_counter()
        for i, (t, seed) in enumerate(todo, 1):
            row = one_run(name, t, seed)
            left = (time.perf_counter() - start) / i * (len(todo) - i) / 60
            log.info("[%s] %d/%d t=%d seed=%d on %s: ROC-AUC %.4f, train %.2fs, test %.3fs, about %.0f min left",
                     name, len(grid) - len(todo) + i, len(grid), t, seed, MODEL_DEVICE[name], row["roc_auc"],
                     row["train_seconds"], row["test_seconds"], left)
        log.info("[%s] finished", name)
    log.info("All done. Results in %s", PER_WINDOW)


if __name__ == "__main__":
    main()
