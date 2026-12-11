"""The "Neural Networks" extension — reproducible experiment diary.

This module plays NO part in the v2 / block 4 selection. It builds the material
of the block 5 experiment diary: a starter MLP, then a series of controlled
experiments (one thing changes at a time), each instrumented epoch by epoch.

Evaluation protocol (corrected): each arm of E0 to E3 is evaluated on ``SEEDS``
INDEPENDENT runs (one network per run, ``n_seeds=1``); we report the mean ± the
standard deviation (SD) across seeds. A gap between two arms is an "effect" only
if ``|Δ|`` exceeds 2 standard errors of the difference of two means,
``SE = sqrt(σa²/na + σb²/nb)``; otherwise it is "indistinguishable from noise".
The report shows the number of standard errors. E4 compares "1 network"
(distribution over the seeds) with "the mean of 5 networks" (one run,
``n_seeds=5``): a single value against a spread, hence NO noise verdict.

Safeguards (RULES of the extension):
- 1996 is NEVER used: every experiment runs on the "pseudo" split (training on
  1994, evaluation on 1995); the final confirmation runs on the anchored CV
  restricted to <= 1995. ``assert_no_1996`` checks every data frame that enters
  an experiment.
- Shared preprocessing: common stage A (``features.build_clean_stage``), then
  stage B, "one-hot" (tabular MLP) or "native" (embeddings).
- Determinism: fixed seeds, CPU, a single torch thread.
- Every number in the reports comes from a CSV in ``reports/nn/results``, never
  copied by hand. ``experiments_results.md`` is REGENERATED; Observation /
  Result / Reading are filled from the CSVs; Hypothesis / Action / Conclusion
  point to the sections of ``reports/nn/diary.md`` (the diary).

Usage:
    python src/nn_experiments.py --exp E0        # one experiment
    python src/nn_experiments.py --exp all       # E0..E4 + final confirmation
    python src/nn_experiments.py --exp all --smoke   # quick version (CI)
    python src/nn_experiments.py --exp regen     # all E0-E4 figures + report from the CSVs (no retraining)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             roc_auc_score)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402
from torch import nn  # noqa: E402

import eda  # noqa: E402
import estimators as ES  # noqa: E402
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import models as M  # noqa: E402

PROJECT_ROOT = eda.PROJECT_ROOT
CONFIG_PATH = PROJECT_ROOT / "configs" / "bloc2_v2.yaml"
FEATURE_SET = "fs_basepolicy"               # reference feature set (as in deployment)
MLFLOW_EXPERIMENT = "nn-extension"

# 5 independent runs (one network each) to estimate the mean and the noise.
SEEDS = [0, 1, 2, 3, 4]

RESULTS_DIR = PROJECT_ROOT / "reports" / "nn" / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "nn" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "nn" / "experiments_results.md"

# Columns of the per-epoch history (identical to EmbeddingMLPClassifier).
HISTORY_COLS = ["seed", "epoch", "train_loss", "val_loss", "val_pr_auc", "val_roc_auc",
                "grad_norm_mean", "grad_norm_max", "val_mean_proba"]

# Parallel processes (torch stays on one thread in each process: every run sets
# its own seeds, so the result does not depend on the number of processes).
N_JOBS = int(os.environ.get("NN_JOBS", max(1, (os.cpu_count() or 2) - 2)))
TIMINGS_PATH = RESULTS_DIR / "timings.csv"
# gzip without timestamp: two executions write the same bytes.
GZIP = {"method": "gzip", "mtime": 0}


def machine_info() -> dict[str, str]:
    """Machine and versions, copied into ``timings.csv`` (never into the result
    CSVs, which must stay identical from one execution to the next)."""
    import sklearn
    return {"machine": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(), "torch": torch.__version__,
            "sklearn": sklearn.__version__, "n_jobs": str(N_JOBS)}


def write_timings(exp: str, rows: list[dict[str, Any]]) -> None:
    """Fit durations of experiment ``exp`` in ``timings.csv`` (replaces the
    previous rows of this experiment). File excluded from the determinism
    checks: a duration changes at every execution."""
    df = pd.DataFrame(rows)
    for k, v in machine_info().items():
        df[k] = v
    df.insert(0, "experiment", exp)
    if TIMINGS_PATH.exists():
        old = pd.read_csv(TIMINGS_PATH)
        df = pd.concat([old[old["experiment"] != exp], df], ignore_index=True)
    TIMINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TIMINGS_PATH, index=False)

def _diary_ref(exp: str) -> str:
    """Pointer to the matching section of the diary (reports/nn/diary.md).

    The Hypothesis / Action / Conclusion fields are written in the diary; the
    generator therefore no longer writes "to be written" but points to it.
    """
    return (f"written in the diary, [`diary.md`](diary.md), section {exp} "
            f"(details in [`diary_appendix.md`](diary_appendix.md)).")


# --------------------------------------------------------------------------- #
# "Plain" tabular MLP (no embeddings) in scikit-learn format
# --------------------------------------------------------------------------- #
class PlainNet(nn.Module):
    """Dense MLP: standardised one-hot input -> ReLU layers -> logit."""

    def __init__(self, n_in: int, hidden_layers: Iterable[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden_layers:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(1)


class PlainMLPClassifier(ClassifierMixin, BaseEstimator):
    """The "plain" tabular MLP: the one-hot counterpart of ``EmbeddingMLPClassifier``.

    Same scikit-learn contract (``fit`` / ``predict_proba[:, 1]``) and same
    instrumentation (``history_`` per seed and per epoch, same columns). The only
    substantive difference from the deployed estimator is how categories are
    represented: here, a dense matrix already one-hot encoded and standardised.

    - ``early_stopping``: if ``True``, picks the epoch on the validation PR-AUC
      (the last ``validation_fraction`` rows of the training set in
      ``PolicyNumber`` order, which is not chronological within a year) and
      restores the best weights. If ``False`` (starter MLP, E0), trains for
      exactly ``max_epochs`` epochs and keeps the final weights, so that
      overfitting can be observed in ``history_``.
    - ``n_seeds`` networks averaged (mean of the logits).

    ``record_history`` only READS the state of the network; it consumes no
    random draw.
    """

    def __init__(self, hidden_layers: Iterable[int] = (64,), dropout: float = 0.0,
                 learning_rate: float = 1e-3, weight_decay: float = 0.0,
                 batch_size: int = 256, pos_weight: float = 1.0, max_epochs: int = 100,
                 early_stopping: bool = False, patience: int = 15,
                 validation_fraction: float = 0.15, min_epochs: int = 0,
                 refit_full: bool = False, n_seeds: int = 1, record_history: bool = False,
                 random_state: int = eda.RANDOM_STATE):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.min_epochs = min_epochs            # warm-up epochs before early stopping
        self.refit_full = refit_full
        self.n_seeds = n_seeds
        self.record_history = record_history
        self.random_state = random_state

    @staticmethod
    def _matrix(X: Any) -> np.ndarray:
        arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _train_one(self, seed: int, Xtr: np.ndarray, ytr: np.ndarray, epochs: int,
                   val: tuple[np.ndarray, np.ndarray] | None,
                   record: bool = False) -> tuple[Any, int, list[dict[str, float]]]:
        torch.manual_seed(seed)
        net = PlainNet(Xtr.shape[1], self.hidden_layers, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(self.pos_weight)))
        x = torch.from_numpy(Xtr)
        target = torch.from_numpy(ytr.astype(np.float32))
        gen = torch.Generator().manual_seed(seed)
        best_ap, best_epoch, best_state, waited = -np.inf, epochs, None, 0
        history: list[dict[str, float]] = []
        for epoch in range(1, epochs + 1):
            net.train()
            batch_losses: list[float] = []
            grad_norms: list[float] = []
            for idx in torch.randperm(len(target), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(x[idx]), target[idx])
                loss.backward()
                if record:
                    batch_losses.append(float(loss.item()))
                    grad_norms.append(ES.EmbeddingMLPClassifier._grad_norm(net))
                opt.step()
            if val is None:
                continue
            val_logits = self._logits(net, val[0])
            ap = average_precision_score(val[1], val_logits)
            if record:
                history.append(ES.EmbeddingMLPClassifier._epoch_record(
                    seed, epoch, batch_losses, grad_norms, val_logits, val[1], loss_fn, ap))
            if not self.early_stopping:
                best_epoch = epoch
            elif epoch >= self.min_epochs:       # warm-up: no selection, no patience before
                if ap > best_ap:
                    best_ap, best_epoch, waited = ap, epoch, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
        if self.early_stopping and best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, best_epoch, history

    @staticmethod
    def _logits(net: Any, X: np.ndarray) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return net(torch.from_numpy(X)).numpy()

    def fit(self, X: Any, y: Any) -> "PlainMLPClassifier":
        Xm = self._matrix(X)
        y = np.asarray(y).astype(int)
        self.n_features_in_ = Xm.shape[1]
        self.classes_ = np.array([0, 1])
        n_val = int(np.ceil(self.validation_fraction * len(Xm)))
        fit_part = slice(0, len(Xm) - n_val)
        val = (Xm[-n_val:], y[-n_val:])
        assert val[1].sum() > 0, "no fraud in the validation part"
        with ES.torch_single_thread():
            self.nets_, self.best_epochs_, self.history_ = [], [], []
            for i in range(self.n_seeds):
                seed = self.random_state + i
                net, epoch, hist = self._train_one(seed, Xm[fit_part], y[fit_part],
                                                   self.max_epochs, val,
                                                   record=self.record_history)
                if self.refit_full:
                    net, _, _ = self._train_one(seed, Xm, y, epoch, None)
                self.nets_.append(net)
                self.best_epochs_.append(epoch)
                self.history_.extend(hist)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "nets_")
        Xm = self._matrix(X)
        with ES.torch_single_thread():
            logits = np.mean([self._logits(net, Xm) for net in self.nets_], axis=0)
        p = 1.0 / (1.0 + np.exp(-logits.astype(float)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Data — 1996 safeguard
# --------------------------------------------------------------------------- #
def assert_no_1996(df: pd.DataFrame, cfg: dict[str, Any], where: str) -> None:
    """Fails if a 1996 row enters an experiment."""
    year_col = cfg["split"]["year_col"]
    forbidden = set(cfg["split"]["test_years"])          # [1996]
    present = set(df[year_col].unique())
    leaked = forbidden.intersection(present)
    assert not leaked, f"{where}: forbidden years {sorted(leaked)} (1996 must never enter)"
    assert int(df[year_col].max()) <= 1995, f"{where}: max year {int(df[year_col].max())} > 1995"


def load_pseudo_split(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series,
                                                    pd.DataFrame, pd.Series]:
    """The "pseudo" split: training on 1994, evaluation on 1995. Never 1996."""
    train, test = F.temporal_split(F.load_model_frame(), cfg, pseudo=True)
    assert_no_1996(train, cfg, "pseudo-train")
    assert_no_1996(test, cfg, "pseudo-eval")
    Xtr, ytr = F.split_xy(train)
    Xte, yte = F.split_xy(test)
    return Xtr, ytr, Xte, yte


def load_cv_frame(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Frame of the anchored CV (<= 1995): ONLY the training set (1994-95) is kept."""
    train, _ = F.temporal_split(F.load_model_frame(), cfg, pseudo=False)
    assert_no_1996(train, cfg, "cv-frame")
    return F.split_xy(train)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def plain_pipeline(columns: Iterable[str], cfg: dict[str, Any], params: dict[str, Any],
                   seed: int, record_history: bool = True) -> Pipeline:
    """Stage A + standardised one-hot + plain MLP (dense matrix)."""
    prep = F.build_two_stage("onehot", columns, cfg, FEATURE_SET)
    clf = PlainMLPClassifier(random_state=seed, record_history=record_history, **params)
    return Pipeline([("prep", prep), ("clf", clf)])


def embedding_pipeline(columns: Iterable[str], cfg: dict[str, Any], params: dict[str, Any],
                       seed: int, record_history: bool = True, min_epochs: int = 0,
                       early_stopping_metric: str = "pr_auc") -> Pipeline:
    """Native stage A + embedding MLP (the deployed estimator), parameterised.

    ``min_epochs`` and ``early_stopping_metric`` are used by the E3b fix.
    """
    prep = F.build_two_stage("native", columns, cfg, FEATURE_SET)
    clf = ES.EmbeddingMLPClassifier(random_state=seed, record_history=record_history,
                                    min_epochs=min_epochs,
                                    early_stopping_metric=early_stopping_metric, **params)
    return Pipeline([("prep", prep), ("clf", clf)])


def eval_metrics(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Ranking and calibration metrics on a given set."""
    proba = pipe.predict_proba(X)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "mean_proba": float(np.mean(proba)),
    }, proba


# --------------------------------------------------------------------------- #
# Experiment definitions (one thing changes per experiment)
# --------------------------------------------------------------------------- #
# Starter MLP (E0): [64] ReLU, Adam, lr 1e-3, batch 256, pos_weight 1,
# dropout 0, weight_decay 0, 100 FIXED epochs (no early stopping), 1 network.
STARTER = dict(hidden_layers=[64], dropout=0.0, weight_decay=0.0, learning_rate=1e-3,
               batch_size=256, pos_weight=1.0, max_epochs=100, early_stopping=False,
               patience=15, validation_fraction=0.15, refit_full=False, n_seeds=1)

# "Reasonable" regularized config (end of E2), basis of E3 and E4.
REGULARIZED = {**STARTER, "early_stopping": True, "dropout": 0.3, "weight_decay": 1e-4}


def _emb_params(base: dict[str, Any]) -> dict[str, Any]:
    """Params of an embedding MLP built from a plain-MLP config (without ``early_stopping``)."""
    emb = {k: v for k, v in base.items() if k != "early_stopping"}
    emb["max_embedding_dim"] = 8
    return emb


def smoke_overrides(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    out["max_epochs"] = min(out["max_epochs"], 6)
    out["patience"] = min(out.get("patience", 15), 2)
    out["n_seeds"] = min(out.get("n_seeds", 1), 2)
    return out


def experiment_arms(exp: str, ytr: pd.Series) -> list[dict[str, Any]]:
    """Arms of an experiment: name, model, params, what changes, E3b options.

    The ``changed`` descriptions are stored verbatim in the ``changed`` column of
    ``<E>_summary.csv`` (and in the MLflow tags). They are kept in their original
    (French) wording so that a rerun writes byte-identical CSVs; the report
    displays them in English through ``CHANGED_EN``."""
    ratio = M.neg_pos_ratio(ytr)
    sqrt_ratio = math.sqrt(ratio)
    if exp == "E0":
        return [dict(variant="starter", model="plain", params=STARTER,
                     changed="MLP de départ (aucune régularisation, 100 époques fixes)")]
    if exp == "E1":
        return [
            dict(variant="pos_weight=1", model="plain", params={**STARTER, "pos_weight": 1.0},
                 changed="pos_weight = 1 (référence)"),
            dict(variant="pos_weight=sqrt(neg/pos)", model="plain",
                 params={**STARTER, "pos_weight": sqrt_ratio},
                 changed=f"pos_weight = sqrt(neg/pos) = {sqrt_ratio:.3f}"),
            dict(variant="pos_weight=neg/pos", model="plain",
                 params={**STARTER, "pos_weight": ratio},
                 changed=f"pos_weight = neg/pos = {ratio:.3f}"),
        ]
    if exp == "E2":
        return [
            dict(variant="starter", model="plain", params=STARTER,
                 changed="MLP de départ (référence E0, SANS arrêt précoce)"),
            dict(variant="+arret_precoce", model="plain",
                 params={**STARTER, "early_stopping": True},
                 changed="arrêt précoce (patience 15) ajouté au MLP de départ"),
            dict(variant="+dropout0.3", model="plain",
                 params={**STARTER, "early_stopping": True, "dropout": 0.3},
                 changed="dropout 0.3 ajouté"),
            dict(variant="+weight_decay1e-4", model="plain",
                 params={**STARTER, "early_stopping": True, "dropout": 0.3,
                         "weight_decay": 1e-4},
                 changed="weight_decay 1e-4 ajouté"),
        ]
    if exp == "E3":
        emb = _emb_params(REGULARIZED)
        return [
            dict(variant="starter", model="plain", params=STARTER,
                 changed="MLP de départ (référence E0, SANS arrêt précoce)"),
            dict(variant="one-hot", model="plain", params=REGULARIZED,
                 changed="one-hot + arrêt précoce PR-AUC (config E2)"),
            dict(variant="onehot_min10", model="plain",
                 params={**REGULARIZED, "min_epochs": 10},
                 changed="correctif : one-hot + 10 époques de chauffe"),
            dict(variant="embeddings_naif", model="embedding", params=emb,
                 changed="embeddings + arrêt précoce PR-AUC (naïf)"),
            dict(variant="embeddings_min10", model="embedding", params=emb, min_epochs=10,
                 changed="correctif : embeddings + 10 époques de chauffe"),
            dict(variant="embeddings_valloss", model="embedding", params=emb,
                 early_stopping_metric="loss",
                 changed="correctif : embeddings + arrêt précoce sur la loss de validation"),
        ]
    if exp == "E4":
        return [
            dict(variant="1_reseau", model="plain", params={**REGULARIZED, "n_seeds": 1},
                 changed="1 réseau (distribution sur les seeds)"),
            dict(variant="moyenne_5_reseaux", model="plain",
                 params={**REGULARIZED, "n_seeds": 5}, multi_seed=False,
                 changed="moyenne de 5 réseaux (un run, n_seeds=5)"),
        ]
    raise ValueError(f"unknown experiment: {exp}")


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def arm_option(spec: dict[str, Any], key: str, default: Any) -> Any:
    """EFFECTIVE value of an early-stopping setting for an arm.

    The plain MLP receives ``min_epochs`` in ``params``; the embedding MLP
    receives it at the arm level (``spec``). Audit fix (finding H): the summary
    read only ``spec`` and wrote 0 for ``onehot_min10``, which nevertheless ran
    with 10 warm-up epochs."""
    return spec.get(key, spec["params"].get(key, default))


def fit_one_run(spec: dict[str, Any], cfg: dict[str, Any], frames: tuple, seed: int,
                smoke: bool) -> dict[str, Any]:
    """One run (one random_state): trains, scores training set and 1995, reads the history."""
    Xtr, ytr, Xte, yte = frames
    params = smoke_overrides(spec["params"]) if smoke else spec["params"]
    if spec["model"] == "plain":
        pipe = plain_pipeline(Xtr.columns, cfg, params, seed=seed, record_history=True)
    else:
        pipe = embedding_pipeline(Xtr.columns, cfg, params, seed=seed, record_history=True,
                                  min_epochs=spec.get("min_epochs", 0),
                                  early_stopping_metric=spec.get("early_stopping_metric", "pr_auc"))
    start = time.perf_counter()
    pipe.fit(Xtr, ytr)
    fit_seconds = time.perf_counter() - start
    clf = pipe.named_steps["clf"]
    train_m, _ = eval_metrics(pipe, Xtr, ytr)
    test_m, test_proba = eval_metrics(pipe, Xte, yte)
    hist = pd.DataFrame(clf.history_, columns=HISTORY_COLS)
    hist.insert(0, "run_seed", seed)
    return {"train": train_m, "test": test_m, "test_proba": test_proba,
            "best_epochs": list(getattr(clf, "best_epochs_", [])), "history": hist,
            "fit_seconds": fit_seconds, "seed": seed}


def arm_seeds(spec: dict[str, Any], seeds: list[int]) -> list[int]:
    return seeds if spec.get("multi_seed", True) else [seeds[0]]


def run_arm(spec: dict[str, Any], cfg: dict[str, Any], frames: tuple,
            smoke: bool, seeds: list[int], runs: list[dict[str, Any]] | None = None
            ) -> dict[str, Any]:
    """One arm: several independent runs (seeds), aggregated as mean ± SD.

    ``runs``: runs already computed (parallel execution in ``run_experiment``);
    otherwise they are computed here, sequentially."""
    seeds = arm_seeds(spec, seeds)
    if runs is None:
        runs = [fit_one_run(spec, cfg, frames, seed, smoke) for seed in seeds]
    histories, probas, run_rows, pred_frames = [], [], [], []
    yte = np.asarray(frames[3]).astype(int)
    policy = frames[2]["PolicyNumber"].to_numpy()
    for r in runs:
        h = r["history"].copy()
        h.insert(0, "variant", spec["variant"])
        histories.append(h)
        probas.append(r["test_proba"])
        run_rows.append({"experiment": spec["experiment"], "variant": spec["variant"],
                         "run_seed": r["seed"],
                         **{f"test_{k}": v for k, v in r["test"].items()},
                         **{f"train_{k}": v for k, v in r["train"].items()},
                         "best_epochs": " ".join(str(e) for e in r["best_epochs"])})
        pred_frames.append(pd.DataFrame({"variant": spec["variant"], "run_seed": r["seed"],
                                         "PolicyNumber": policy, "y": yte,
                                         "proba": r["test_proba"]}))
    params = spec["params"]
    summary = {
        "experiment": spec["experiment"], "variant": spec["variant"], "model": spec["model"],
        "changed": spec["changed"], "n_runs": len(seeds),
    }
    for split in ("test", "train"):
        for metric in ("pr_auc", "roc_auc", "brier", "mean_proba"):
            vals = np.array([r[split][metric] for r in runs], dtype=float)
            summary[f"{split}_{metric}_mean"] = float(vals.mean())
            summary[f"{split}_{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
    summary["best_epoch_mean"] = float(np.mean([np.mean(r["best_epochs"]) for r in runs]))
    summary["n_seeds"] = params.get("n_seeds", 1)
    summary["pos_weight"] = params.get("pos_weight", 1.0)
    summary["dropout"] = params.get("dropout", 0.0)
    summary["weight_decay"] = params.get("weight_decay", 0.0)
    summary["min_epochs"] = int(arm_option(spec, "min_epochs", 0))
    summary["es_metric"] = arm_option(spec, "early_stopping_metric", "pr_auc")
    summary["hidden_layers"] = str(params.get("hidden_layers"))
    history_df = pd.concat(histories, ignore_index=True)
    # 1995 probabilities of all the runs pooled (concatenated, not averaged) for the histogram
    pooled = np.concatenate(probas)
    timings = [{"variant": spec["variant"], "seed": r["seed"], "fold": "",
                "fit_seconds": round(r["fit_seconds"], 3)} for r in runs]
    return {"summary": summary, "history": history_df, "pooled_proba": pooled,
            "runs": pd.DataFrame(run_rows), "predictions": pd.concat(pred_frames),
            "timings": timings}


def run_experiment(exp: str, cfg: dict[str, Any], frames: tuple, smoke: bool,
                   seeds: list[int]) -> pd.DataFrame:
    arms = experiment_arms(exp, frames[1])
    for spec in arms:
        spec["experiment"] = exp
    # All the runs (arm x seed) of the experiment in parallel, one process each.
    tasks = [(i, seed) for i, spec in enumerate(arms) for seed in arm_seeds(spec, seeds)]
    results = Parallel(n_jobs=N_JOBS)(
        delayed(fit_one_run)(arms[i], cfg, frames, seed, smoke) for i, seed in tasks)
    by_arm: dict[int, list] = {}
    for (i, _), r in zip(tasks, results):
        by_arm.setdefault(i, []).append(r)
    histories, summaries, proba_by_variant = [], [], {}
    run_tables, pred_tables, timing_rows = [], [], []
    for i, spec in enumerate(arms):
        out = run_arm(spec, cfg, frames, smoke, seeds, runs=by_arm[i])
        histories.append(out["history"])
        summaries.append(out["summary"])
        run_tables.append(out["runs"])
        pred_tables.append(out["predictions"])
        timing_rows += out["timings"]
        proba_by_variant[spec["variant"]] = out["pooled_proba"]
        s = out["summary"]
        print(f"[{exp}] {spec['variant']:<22} "
              f"PR-AUC(1995)={s['test_pr_auc_mean']:.4f}±{s['test_pr_auc_std'] if not math.isnan(s['test_pr_auc_std']) else 0:.4f}  "
              f"ROC={s['test_roc_auc_mean']:.4f}  n_runs={s['n_runs']}")
    history_df = pd.concat(histories, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(RESULTS_DIR / f"{exp}_history.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / f"{exp}_summary.csv", index=False)
    # Per-seed traceability (audit): metrics and 1995 probabilities of every run.
    pd.concat(run_tables, ignore_index=True).to_csv(RESULTS_DIR / f"{exp}_runs.csv", index=False)
    pd.concat(pred_tables, ignore_index=True).to_csv(
        RESULTS_DIR / f"{exp}_predictions.csv.gz", index=False, compression=GZIP)
    write_timings(exp, timing_rows)
    plot_experiment(exp, history_df)
    if exp == "E1":
        plot_score_histogram(exp, proba_by_variant, frames[3])
    _log_mlflow(exp, summary_df, smoke)
    return summary_df


def _retained_epoch_by_seed(exp: str, history: pd.DataFrame) -> dict[tuple, int]:
    """Retained epoch per (variant, seed), with the SAME rule as in training:
    argmax of the validation PR-AUC (or min of the loss if ``es_metric == 'loss'``)
    after the ``min_epochs`` warm-up; last epoch if 100 fixed epochs (no stopping).
    Reproduces ``best_epoch_mean`` of the summary CSVs (checked by a test)."""
    s = pd.read_csv(RESULTS_DIR / f"{exp}_summary.csv").set_index("variant")
    kept: dict[tuple, int] = {}
    for (variant, seed), g in history.groupby(["variant", "seed"], sort=False):
        g = g.sort_values("epoch")
        if float(s.loc[variant, "best_epoch_mean"]) == 100.0:   # 100 fixed epochs
            kept[(variant, seed)] = int(g["epoch"].max())
            continue
        gg = g[g["epoch"] >= int(s.loc[variant, "min_epochs"])]
        if gg.empty:          # warm-up longer than the training: final weights kept
            kept[(variant, seed)] = int(g["epoch"].max())
            continue
        idx =(gg["val_loss"].idxmin() if str(s.loc[variant, "es_metric"]) == "loss"
               else gg["val_pr_auc"].idxmax())
        kept[(variant, seed)] = int(gg.loc[idx, "epoch"])
    return kept


def _plot_experiment_runs(exp: str, history: pd.DataFrame) -> None:
    """E2/E3 — validation PR-AUC per run, WITHOUT survivorship bias (faithful to
    notebook 05, section 3). One subplot per arm: a thin line per seed, a dot at
    the retained epoch, and the mean of the 5 runs where every early-stopped run
    KEEPS its value at the retained epoch until the end (last value carried
    forward, weights restored). The mean "of the runs still training" (the
    survivorship bias of the old figure) is drawn dashed for comparison, and the
    1995 PR-AUC of the table dotted."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(RESULTS_DIR / f"{exp}_summary.csv").set_index("variant")
    variants = list(dict.fromkeys(history["variant"]))
    kept = _retained_epoch_by_seed(exp, history)
    epochs = range(1, int(history["epoch"].max()) + 1)
    ncols = 3
    nrows = int(np.ceil(len(variants) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, v in zip(axes.flat, variants):
        hv = history[history["variant"] == v]
        carried = []
        for seed, g in hv.groupby("seed"):
            g = g.sort_values("epoch")
            ax.plot(g["epoch"], g["val_pr_auc"], color="#999999", lw=0.7, alpha=0.55)
            ke = kept[(v, seed)]
            kv = float(g.loc[g["epoch"] == ke, "val_pr_auc"].iloc[0])
            ax.plot(ke, kv, "o", ms=5, color="#191919", mec="white", mew=1.2, zorder=4)
            serie = g.set_index("epoch")["val_pr_auc"].reindex(epochs)
            carried.append(serie.fillna(kv))              # carried forward after stopping
        mean_cf = pd.concat(carried, axis=1).mean(axis=1)
        survivors = hv.groupby("epoch")["val_pr_auc"].mean()
        ax.plot(survivors.index, survivors, color="#f47230", lw=1.3, ls="--")
        ax.plot(mean_cf.index, mean_cf, color="#257de0", lw=2.2, zorder=3)
        ax.axhline(float(s.loc[v, "test_pr_auc_mean"]), color="#191919", lw=1.0, ls=":")
        ax.set_title(v, fontsize=9)
    for ax in axes.flat[len(variants):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("PR-AUC (val)")
    handles = [
        Line2D([], [], color="#999999", lw=0.7, label="one run (seed)"),
        Line2D([], [], color="#191919", marker="o", ls="", mec="white",
               label="retained epoch (weights restored)"),
        Line2D([], [], color="#257de0", lw=2.2, label="mean of the 5 runs, carried forward"),
        Line2D([], [], color="#f47230", lw=1.3, ls="--",
               label="mean of the runs still training (survivorship bias)"),
        Line2D([], [], color="#191919", lw=1.0, ls=":", label="1995 PR-AUC (table)"),
    ]
    fig.suptitle(f"{exp} — validation PR-AUC per run, redrawn from "
                 f"{exp}_history.csv (no survivorship bias)", fontsize=10)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(FIGURES_DIR / f"{exp}.png", dpi=130)
    plt.close(fig)


def plot_experiment(exp: str, history: pd.DataFrame) -> None:
    """Learning curves (mean over seeds): loss and validation PR-AUC.

    For E2 and E3 (arms with early stopping), the figure is redrawn without
    survivorship bias: see ``_plot_experiment_runs``."""
    if exp in ("E2", "E3"):
        _plot_experiment_runs(exp, history)
        return
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    variants = list(dict.fromkeys(history["variant"]))
    fig, (ax_loss, ax_ap) = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, v in enumerate(variants):
        sub = history[history["variant"] == v].groupby("epoch").mean(numeric_only=True)
        color = cmap(i % 10)
        ax_loss.plot(sub.index, sub["train_loss"], color=color, lw=1.6, label=f"{v} — train")
        ax_loss.plot(sub.index, sub["val_loss"], color=color, lw=1.2, ls="--", label=f"{v} — val")
        ax_ap.plot(sub.index, sub["val_pr_auc"], color=color, lw=1.6, label=v)
    ax_loss.set_title(f"{exp} — loss (train —, val --), mean over seeds")
    ax_loss.set_xlabel("epoch"); ax_loss.set_ylabel("weighted BCE")
    ax_ap.set_title(f"{exp} — validation PR-AUC")
    ax_ap.set_xlabel("epoch"); ax_ap.set_ylabel("PR-AUC (val)")
    ax_ap.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{exp}.png", dpi=130)
    plt.close(fig)


def plot_score_histogram(exp: str, proba_by_variant: dict[str, np.ndarray],
                         yte: pd.Series) -> None:
    """Histogram of the predicted scores on 1995, per arm (prevalence as a marker)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prevalence = float(np.mean(np.asarray(yte)))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0, 1, 41)
    cmap = plt.get_cmap("tab10")
    for i, (v, p) in enumerate(proba_by_variant.items()):
        ax.hist(p, bins=bins, histtype="step", lw=1.8, color=cmap(i % 10),
                density=True, label=v)
    ax.axvline(prevalence, color="black", ls=":", lw=1.2,
               label=f"1995 prevalence = {prevalence:.3f}")
    ax.set_title(f"{exp} — distribution of the predicted scores on 1995")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{exp}_scores.png", dpi=130)
    plt.close(fig)


def pooled_probas_from_predictions(preds: pd.DataFrame) -> tuple[dict[str, np.ndarray],
                                                                  pd.Series]:
    """Rebuilds the inputs of ``plot_score_histogram`` from ``<E>_predictions.csv.gz``.

    Same inputs as in ``run_experiment``: per variant (in arm order), the 1995
    probabilities of all its runs concatenated in run-seed order (``pooled_proba``
    of ``run_arm``), and the 1995 labels of one run (identical for every run)."""
    proba_by_variant = {
        v: np.concatenate([g["proba"].to_numpy() for _, g in gv.groupby("run_seed", sort=False)])
        for v, gv in preds.groupby("variant", sort=False)}
    first = preds[(preds["variant"] == preds["variant"].iloc[0])
                  & (preds["run_seed"] == preds["run_seed"].iloc[0])]
    return proba_by_variant, first["y"]


def regen_figures() -> None:
    """Redraws every E0–E4 figure from the CSVs, without retraining any network:
    ``<E>.png`` from ``<E>_history.csv`` (and ``<E>_summary.csv`` for E2/E3), and
    ``E1_scores.png`` from ``E1_predictions.csv.gz``."""
    for exp in ALL_EXPERIMENTS:
        hist_path = RESULTS_DIR / f"{exp}_history.csv"
        if hist_path.exists():
            plot_experiment(exp, pd.read_csv(hist_path))
    pred_path = RESULTS_DIR / "E1_predictions.csv.gz"
    if pred_path.exists():
        proba_by_variant, yte = pooled_probas_from_predictions(pd.read_csv(pred_path))
        plot_score_histogram("E1", proba_by_variant, yte)


def _log_mlflow(exp: str, summary_df: pd.DataFrame, smoke: bool) -> None:
    """Logs one MLflow run per arm (means). Never blocking."""
    try:
        import mlflow
        cfg = F.load_config(CONFIG_PATH)
        mlflow.set_tracking_uri(_tracking_uri(cfg))
        mlflow.set_experiment(MLFLOW_EXPERIMENT + ("-smoke" if smoke else ""))
        for _, row in summary_df.iterrows():
            with mlflow.start_run(run_name=f"{exp}:{row['variant']}"):
                mlflow.set_tags({"experiment": exp, "variant": row["variant"],
                                 "model": row["model"], "changed": row["changed"]})
                mlflow.log_params({k: row[k] for k in
                                   ("n_runs", "n_seeds", "pos_weight", "dropout",
                                    "weight_decay", "min_epochs", "es_metric", "hidden_layers")})
                mlflow.log_metrics({k: float(row[k]) for k in
                                    ("test_pr_auc_mean", "test_pr_auc_std", "test_roc_auc_mean",
                                     "train_pr_auc_mean", "test_brier_mean", "test_mean_proba_mean")
                                    if not math.isnan(float(row[k]))})
    except Exception as err:                             # noqa: BLE001
        warnings.warn(f"MLflow not logged ({exp}): {err}")


def _tracking_uri(cfg: dict[str, Any]) -> str:
    uri = cfg["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        return prefix + str(PROJECT_ROOT / uri[len(prefix):])
    return uri


# --------------------------------------------------------------------------- #
# Final confirmation: retained config (v2) in the anchored CV (<= 1995)
# --------------------------------------------------------------------------- #
def retained_mlp_params() -> dict[str, Any]:
    path = PROJECT_ROOT / "reports" / "v2" / "results" / "best_params.json"
    best = json.loads(path.read_text(encoding="utf-8"))
    return M.strip_prefix(best[f"mlp__{FEATURE_SET}"])


def run_final_confirmation(cfg: dict[str, Any], smoke: bool) -> pd.DataFrame:
    """Retained config, instrumented, in the anchored CV restricted to <= 1995."""
    X, y = load_cv_frame(cfg)
    params = retained_mlp_params()
    if smoke:
        params = {**params, "max_epochs": 6, "n_seeds": 2, "patience": 2}
    splitter = E.make_splitter(cfg)
    histories, rows = [], []
    for fold, (tr, va) in enumerate(splitter.split(X), start=1):
        pipe = embedding_pipeline(X.columns, cfg, params, seed=eda.RANDOM_STATE,
                                  record_history=True)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        proba = pipe.predict_proba(X.iloc[va])[:, 1]
        ap = float(average_precision_score(y.iloc[va], proba))
        hist = pd.DataFrame(pipe.named_steps["clf"].history_, columns=HISTORY_COLS)
        hist.insert(0, "fold", fold)
        histories.append(hist)
        rows.append({"fold": fold, "n_train": len(tr), "n_val": len(va), "val_pr_auc": ap,
                     "val_roc_auc": float(roc_auc_score(y.iloc[va], proba))})
        print(f"[final] fold {fold}  PR-AUC={ap:.4f}  (n_train={len(tr)}, n_val={len(va)})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, ignore_index=True).to_csv(RESULTS_DIR / "final_history.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "final_summary.csv", index=False)
    return summary


# --------------------------------------------------------------------------- #
# Auto-generated report (figures read from the CSVs)
# --------------------------------------------------------------------------- #
EXPERIMENT_TITLES = {
    "E0": "E0 — Starter MLP (showing overfitting)",
    "E1": "E1 — Class imbalance (pos_weight)",
    "E2": "E2 — Regularization (early stopping, dropout, weight decay)",
    "E3": "E3 — Categories: one-hot vs NAIVE embeddings vs FIXED embeddings",
    "E4": "E4 — Network variance (1 network vs mean of 5)",
}

OBSERVATIONS = {
    "E0": "Starter MLP, 100 fixed epochs, tracked epoch by epoch (5 seeds). The "
          "evidence of overfitting is the dip in the validation loss followed by "
          "its rise while the training loss keeps decreasing.",
    "E1": "With architecture and regularization held constant, only pos_weight "
          "changes. The effect is read on the 1995 PR-AUC, but also on calibration "
          "(Brier) and on the mean predicted probability (1995 prevalence ≈ 5.8%).",
    "E2": "Starting from the starter MLP, one regularizer is added at a time: "
          "early stopping, then dropout 0.3, then weight_decay 1e-4.",
    "E3": "Problem detected in the NAIVE embedding network (early stopping on the "
          "validation PR-AUC); two fixes tested: 10 warm-up epochs before stopping "
          "is allowed, and early stopping on the validation loss.",
    "E4": "Same regularized configuration; the distribution of a single network "
          "(5 seeds) is compared with the mean of 5 networks (one run).",
}

# English display of the ``changed`` column of ``<E>_summary.csv``, whose stored
# values keep the wording written by ``experiment_arms`` (CSV values, unchanged).
CHANGED_EN = {
    "MLP de départ (aucune régularisation, 100 époques fixes)":
        "starter MLP (no regularization, 100 fixed epochs)",
    "pos_weight = 1 (référence)": "pos_weight = 1 (reference)",
    "MLP de départ (référence E0, SANS arrêt précoce)":
        "starter MLP (E0 reference, NO early stopping)",
    "arrêt précoce (patience 15) ajouté au MLP de départ":
        "early stopping (patience 15) added to the starter MLP",
    "dropout 0.3 ajouté": "dropout 0.3 added",
    "weight_decay 1e-4 ajouté": "weight_decay 1e-4 added",
    "one-hot + arrêt précoce PR-AUC (config E2)": "one-hot + PR-AUC early stopping (E2 config)",
    "correctif : one-hot + 10 époques de chauffe": "fix: one-hot + 10 warm-up epochs",
    "embeddings + arrêt précoce PR-AUC (naïf)": "embeddings + PR-AUC early stopping (naive)",
    "correctif : embeddings + 10 époques de chauffe": "fix: embeddings + 10 warm-up epochs",
    "correctif : embeddings + arrêt précoce sur la loss de validation":
        "fix: embeddings + early stopping on the validation loss",
    "1 réseau (distribution sur les seeds)": "1 network (distribution over the seeds)",
    "moyenne de 5 réseaux (un run, n_seeds=5)": "mean of 5 networks (one run, n_seeds=5)",
}


def _changed_en(text: str) -> str:
    """English display of a ``changed`` value (unknown values are shown as stored)."""
    return CHANGED_EN.get(text, text)


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "—"
        return str(int(x)) if x.is_integer() else f"{x:.4f}"
    return str(x)


def _pm(mean: float, std: float) -> str:
    """'mean ± SD' (or just the mean if there is a single run)."""
    if math.isnan(std):
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def _result_table(df: pd.DataFrame) -> str:
    cols = ["variant", "changed", "PR-AUC(1995)", "ROC-AUC(1995)", "Brier", "mean proba",
            "PR-AUC(train)", "best_epoch", "n_runs"]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([
            str(r["variant"]), _changed_en(str(r["changed"])),
            _pm(r["test_pr_auc_mean"], r["test_pr_auc_std"]),
            _pm(r["test_roc_auc_mean"], r["test_roc_auc_std"]),
            _pm(r["test_brier_mean"], r["test_brier_std"]),
            _pm(r["test_mean_proba_mean"], r["test_mean_proba_std"]),
            _pm(r["train_pr_auc_mean"], r["train_pr_auc_std"]),
            _fmt(float(r["best_epoch_mean"])), str(int(r["n_runs"]))]) + " |")
    return "\n".join(lines)


# Reference arm of the verdict, per experiment (comparison at equal fix for E3).
# E4 is absent: a single value (mean of 5 networks) cannot be compared with a
# spread, hence no noise verdict.
VERDICT_REFERENCE = {"E1": "pos_weight=1", "E2": "starter", "E3": "onehot_min10"}


def _diff_se(row: pd.Series, ref: pd.Series) -> float:
    """Standard error of the difference of two independent means:
    ``SE = sqrt(σa²/na + σb²/nb)``, read from the ``test_pr_auc_std`` / ``n_runs`` columns."""
    def var(r: pd.Series) -> float:
        std = float(r["test_pr_auc_std"])
        return 0.0 if math.isnan(std) else std ** 2 / float(r["n_runs"])
    return math.sqrt(var(row) + var(ref))


def _noise_verdict(exp: str, df: pd.DataFrame) -> str:
    """Compares each arm with the reference of the experiment. A gap is an *effect*
    only if ``|Δ|`` exceeds 2 standard errors of the difference (``SE``); the number
    of SE is shown. No verdict for E4 (a single value against a spread)."""
    if exp == "E4" or exp not in VERDICT_REFERENCE or len(df) < 2:
        return ""
    ref_variant = VERDICT_REFERENCE[exp]
    ref_rows = df[df["variant"] == ref_variant]
    ref = ref_rows.iloc[0] if not ref_rows.empty else df.iloc[0]
    ref_mean, ref_std = ref["test_pr_auc_mean"], ref["test_pr_auc_std"]
    out = [f"**Reading (auto).** Reference: *{ref['variant']}* "
           f"(PR-AUC {_pm(ref_mean, ref_std)}). Standard error of the difference of two "
           f"means: `SE = sqrt(σa²/na + σb²/nb)`. A gap is called an *effect* if "
           f"|Δ| ≥ 2 SE; otherwise it is *indistinguishable from noise*."]
    for _, r in df.iterrows():
        if r["variant"] == ref["variant"]:
            continue
        diff = r["test_pr_auc_mean"] - ref_mean
        se = _diff_se(r, ref)
        n_se = abs(diff) / se if se > 0 else float("inf")
        verdict = "effect" if abs(diff) >= 2 * se else "indistinguishable from noise"
        line = (f"- *{r['variant']}*: Δ PR-AUC = {diff:+.4f} "
                f"(SE {se:.4f}, i.e. {n_se:.1f} SE) → **{verdict}**.")
        if verdict == "effect":
            line += _bootstrap_note(exp, r["variant"], ref["variant"])
        out.append(line)
    return "\n".join(out)


def _bootstrap_note(exp: str, variant: str, ref_variant: str) -> str:
    """For a gap flagged as an *effect* (seed noise only), the seeds + claims CI
    read from ``bootstrap_D.csv`` (claims of 1995 resampled too), if computed."""
    path = RESULTS_DIR / "bootstrap_D.csv"
    if not path.exists():
        return ""
    b = pd.read_csv(path)
    row = b[(b["experiment"] == exp) & (b["arm_a"] == variant) & (b["arm_b"] == ref_variant)]
    sign = 1.0
    if row.empty:
        row = b[(b["experiment"] == exp) & (b["arm_a"] == ref_variant) & (b["arm_b"] == variant)]
        sign = -1.0
    if row.empty:
        return ""
    r = row.iloc[0]
    lo, hi = sorted((sign * r["ci_seeds_claims_low"], sign * r["ci_seeds_claims_high"]))
    solid = "solid gain" if bool(r["solid_gain"]) else "not a solid gain: the CI contains 0"
    return (f" Seeds + claims 95% CI (`bootstrap_D.csv`): [{lo:+.4f}, {hi:+.4f}] → "
            f"**{solid}**.")


def _e0_overfit_block() -> str:
    """E0 evidence of overfitting: minimum validation loss vs final epoch (mean over seeds)."""
    path = RESULTS_DIR / "E0_history.csv"
    if not path.exists():
        return ""
    h = pd.read_csv(path)
    rows = []
    for seed, g in h.groupby("run_seed"):
        g = g.sort_values("epoch")
        imin = g["val_loss"].idxmin()
        e_star = int(g.loc[imin, "epoch"])
        last = g.iloc[-1]
        rows.append({
            "epoch_val_min": e_star,
            "train_loss@min": float(g.loc[imin, "train_loss"]),
            "val_loss@min": float(g.loc[imin, "val_loss"]),
            "train_loss@100": float(last["train_loss"]),
            "val_loss@100": float(last["val_loss"]),
            "val_loss_rise": float(last["val_loss"] - g.loc[imin, "val_loss"]),
            "train_val_gap@100": float(last["val_loss"] - last["train_loss"]),
        })
    d = pd.DataFrame(rows).mean()
    return (
        "**Evidence of overfitting** (mean over the seeds, source "
        "`reports/nn/results/E0_history.csv`):\n\n"
        f"- minimum validation loss at epoch **{d['epoch_val_min']:.0f}** "
        f"(train {d['train_loss@min']:.4f}, val {d['val_loss@min']:.4f});\n"
        f"- at epoch 100: train {d['train_loss@100']:.4f}, val {d['val_loss@100']:.4f};\n"
        f"- the training loss keeps decreasing while the validation loss RISES by "
        f"**{d['val_loss_rise']:+.4f}** from its minimum;\n"
        f"- train/validation gap at epoch 100: **{d['train_val_gap@100']:+.4f}**.\n"
    )


def generate_report(experiments: list[str]) -> None:
    parts = [
        "# Neural Networks extension — experiment results\n",
        "> **Auto-generated** file, written by `src/nn_experiments.py`. Every number "
        "comes from a CSV in `reports/nn/results/`. No 1996 row enters any "
        "experiment (pseudo split 1994→1995; final confirmation in anchored CV ≤ 1995).\n",
        "> Protocol: each arm of E0 to E3 is evaluated on **5 independent runs** "
        "(seeds 0–4, one network per run), reported as **mean ± standard deviation "
        "(SD)**. A gap between two arms is an **effect** only if **|Δ| ≥ 2 standard "
        "errors** of the difference, `SE = sqrt(σa²/na + σb²/nb)`; otherwise it is "
        "**indistinguishable from noise**. E4 compares the distribution of one network "
        "with the mean of 5 networks (a single value, hence no noise verdict).\n",
        "> **Hypothesis / Action / Conclusion** fields: written in the diary "
        "[`diary.md`](diary.md), which adds the noise criterion `SE = sqrt(σa²/5 + σb²/5)`. "
        "**Observation / Result / Reading**: filled in automatically. "
        "Main metric: PR-AUC on 1995. Figures: `reports/nn/figures/`.\n",
    ]
    for exp in experiments:
        summary_path = RESULTS_DIR / f"{exp}_summary.csv"
        if not summary_path.exists():
            continue
        df = pd.read_csv(summary_path)
        best = df.loc[df["test_pr_auc_mean"].idxmax()]
        parts += [
            f"\n## {EXPERIMENT_TITLES.get(exp, exp)}\n",
            f"![{exp}](figures/{exp}.png)\n",
            f"**Observation.** {OBSERVATIONS.get(exp, '')}\n",
        ]
        if exp == "E0":
            parts.append(_e0_overfit_block())
        if exp == "E1":
            parts.append("Score histogram: `figures/E1_scores.png`.\n")
            parts.append("![E1 scores](figures/E1_scores.png)\n")
        parts += [
            f"**Hypothesis.** {_diary_ref(exp)}\n",
            f"**Action.** {_diary_ref(exp)}\n",
            f"**Result** (source: `reports/nn/results/{exp}_summary.csv`)\n",
            _result_table(df),
            "",
            _noise_verdict(exp, df),
            f"\nBest arm on 1995: **{best['variant']}** "
            f"(PR-AUC = {best['test_pr_auc_mean']:.4f}).\n",
            f"**Conclusion.** {_diary_ref(exp)}\n",
        ]
        if exp == "E3":
            emb = df[df["variant"] == "embeddings_naif"]
            if not emb.empty:
                e = emb.iloc[0]
                parts.append(
                    "\n**Collapse check (naive embeddings).** On the TRAINING set: "
                    f"PR-AUC {e['train_pr_auc_mean']:.4f}, ROC-AUC "
                    f"{e['train_roc_auc_mean']:.4f}; on 1995: PR-AUC "
                    f"{e['test_pr_auc_mean']:.4f}, ROC-AUC {e['test_roc_auc_mean']:.4f}. "
                    "Weak performance on the training set TOO (rather than a high "
                    "training ROC with a low test ROC) points to a learning failure "
                    "(stopping on an early noise peak), not to swapped labels or "
                    "columns.\n")
    final_path = RESULTS_DIR / "final_summary.csv"
    if final_path.exists():
        fdf = pd.read_csv(final_path)
        head = ["fold", "n_train", "n_val", "val_pr_auc", "val_roc_auc"]
        tbl = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
        for _, r in fdf.iterrows():
            tbl.append("| " + " | ".join(_fmt(r[c]) for c in head) + " |")
        parts += [
            "\n## Final confirmation — retained config (v2) in anchored CV (≤ 1995)\n",
            "The MLP hyperparameters retained in v2 "
            "(`reports/v2/results/best_params.json`), instrumented, run in the "
            "anchored CV. The instrumentation therefore works in the real pipeline; "
            "`reports/nn/results/final_history.csv` holds the per-fold history.\n",
            "\n".join(tbl),
            f"\nMean PR-AUC over the folds: **{fdf['val_pr_auc'].mean():.4f}** "
            f"(± {fdf['val_pr_auc'].std(ddof=1):.4f}).\n",
        ]
    parts += [
        "\n## Limitations\n",
        "- **Selection on 1995.** The `min_epochs=10` fix was chosen and then "
        "evaluated on the same 1995 data (pseudo split). The 1995 figures for this "
        "arm are therefore a **slightly optimistic** estimate; a truly independent "
        "evaluation would need a third time period (out of scope, since 1996 stays "
        "off-limits here).\n",
        "- **No impact on deployment.** These experiments do NOT change the "
        "configuration retained in v2 (tuned embeddings, 5 seeds, CV PR-AUC ≈ 0.154 "
        "at seed 42, reproduced above; its spread across seeds is measured by E7, "
        "`audit_results.md`). `min_epochs` / robust early stopping remain a "
        "**lead for a v3**, not a change to the deployed model.\n",
        "- **Small, noisy validation set.** Early stopping relies on the last 15% "
        "of the training rows in `PolicyNumber` order (which is not chronological "
        "within a year: these rows span the 12 months of 1994), with few frauds: "
        "hence the high seed-to-seed variance of the arms with early stopping and "
        "no warm-up.\n",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(f"Report regenerated: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
ALL_EXPERIMENTS = ["E0", "E1", "E2", "E3", "E4"]
SMOKE_DIR = PROJECT_ROOT / "build" / "nn_smoke"


def use_smoke_outputs() -> None:
    """``--smoke`` writes into ``build/nn_smoke`` (git-ignored): a quick check of
    the pipeline must never overwrite the committed results."""
    global RESULTS_DIR, FIGURES_DIR, REPORT_PATH, TIMINGS_PATH
    RESULTS_DIR = SMOKE_DIR / "results"
    FIGURES_DIR = SMOKE_DIR / "figures"
    REPORT_PATH = SMOKE_DIR / "experiments_results.md"
    TIMINGS_PATH = RESULTS_DIR / "timings.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="NN extension — controlled experiments.")
    parser.add_argument("--exp", default="all", help="E0|E1|E2|E3|E4|final|all|regen")
    parser.add_argument("--smoke", action="store_true", help="quick version (CI)")
    parser.add_argument("--no-final", action="store_true",
                        help="with --exp all, do not run the final confirmation")
    args = parser.parse_args()

    np.random.seed(eda.RANDOM_STATE)
    torch.manual_seed(eda.RANDOM_STATE)
    cfg = F.load_config(CONFIG_PATH)
    if args.smoke:
        use_smoke_outputs()

    if args.exp == "regen":
        # Redraws all the E0-E4 figures and the report FROM THE EXISTING CSVs,
        # without retraining any network.
        regen_figures()
        generate_report(ALL_EXPERIMENTS)
        return

    if args.exp == "final":
        run_final_confirmation(cfg, args.smoke)
        generate_report(ALL_EXPERIMENTS)
        return

    seeds = SEEDS[:2] if args.smoke else SEEDS          # smoke: 2 seeds for the CI
    experiments = ALL_EXPERIMENTS if args.exp == "all" else [args.exp]
    frames = load_pseudo_split(cfg)
    for exp in experiments:
        run_experiment(exp, cfg, frames, args.smoke, seeds)
    if args.exp == "all" and not args.no_final:
        run_final_confirmation(cfg, args.smoke)
    generate_report(ALL_EXPERIMENTS)


if __name__ == "__main__":
    main()
