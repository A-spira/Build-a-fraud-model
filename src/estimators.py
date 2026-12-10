"""Block 2 v2 — custom estimators in scikit-learn format.

Every class follows the contract of the other models: ``fit(X, y)`` then
``predict_proba(X)[:, 1]`` as the ranking score, ``clone``-able (all the
hyperparameters are constructor arguments, nothing is learned before
``fit``), deterministic for a fixed seed, a single core per model
(parallelism is handled by the hyperparameter search).

Input: the output of stage A (``features.build_clean_stage``), i.e. a
DataFrame whose numeric columns are ordinal codes or the age, and whose text
columns are nominal categories.

- ``CatBoostNative``: CatBoost wrapper. ``CatBoostClassifier`` modifies its
  ``cat_features`` argument, which breaks ``sklearn.base.clone``; here the
  categorical columns are detected at ``fit`` time (text columns).
- ``EmbeddingMLPClassifier``: neural network with category embeddings (Guo &
  Berkhahn, 2016), early stopping on the last rows of the training set in
  ``PolicyNumber`` order (not chronological within a year), mean of several
  seeds.
- ``RankAverageClassifier``: ensemble with a fixed composition; mean of the
  ranks (empirical distribution function of each member on its training set).
- ``StageASMOTENC`` + ``ResampledClassifier``: SMOTE-NC ablation, applied to
  the training set only, between stage A and stage B.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_numeric_dtype
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted
from torch import nn

import eda
import features as F


@contextmanager
def torch_single_thread() -> Iterator[None]:
    """Torch on a single thread for the duration of the block (training AND inference).

    On macOS, torch and XGBoost each ship their own OpenMP runtime. If XGBoost
    has already run in the process, a torch parallel region can hang
    indefinitely. A single thread avoids any parallel region and guarantees
    determinism; parallelism is handled by the search.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _frame(X: Any) -> pd.DataFrame:
    assert isinstance(X, pd.DataFrame), "expected input: stage A DataFrame"
    return X


def categorical_columns(X: pd.DataFrame) -> list[str]:
    """Categorical columns of stage A: every non-numeric column."""
    return [c for c in X.columns if not is_numeric_dtype(X[c])]


def as_object_categories(X: pd.DataFrame, cat_cols: Iterable[str]) -> pd.DataFrame:
    """Categories as ``object`` with no missing value (``MISSING_LEVEL``): CatBoost format."""
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype(object).where(X[c].notna(), F.MISSING_LEVEL)
    return X


# --------------------------------------------------------------------------- #
# CatBoost
# --------------------------------------------------------------------------- #
class CatBoostNative(ClassifierMixin, BaseEstimator):
    """CatBoost on native categories (ordered target statistics).

    The text columns of stage A are passed as ``cat_features``: CatBoost
    encodes them with target statistics computed in a random order, without
    leaking the current row, and builds feature crosses itself (Prokhorenkova
    et al., 2018). The numeric columns (ordinal codes, age) keep their order.
    """

    def __init__(self, iterations: int = 500, learning_rate: float = 0.05, depth: int = 6,
                 l2_leaf_reg: float = 3.0, auto_class_weights: str | None = None,
                 boosting_type: str = "Ordered", thread_count: int = 1,
                 random_state: int = eda.RANDOM_STATE):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights
        self.boosting_type = boosting_type
        self.thread_count = thread_count
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "CatBoostNative":
        from catboost import CatBoostClassifier

        X = _frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.cat_features_ = categorical_columns(X)
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, auto_class_weights=self.auto_class_weights,
            boosting_type=self.boosting_type, thread_count=self.thread_count,
            random_seed=self.random_state, cat_features=self.cat_features_,
            verbose=0, allow_writing_files=False)
        self.model_.fit(as_object_categories(X, self.cat_features_), np.asarray(y).astype(int))
        self.classes_ = np.asarray(self.model_.classes_).astype(int)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        X = _frame(X)[list(self.feature_names_in_)]
        return self.model_.predict_proba(as_object_categories(X, self.cat_features_))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# --------------------------------------------------------------------------- #
# Neural network with embeddings
# --------------------------------------------------------------------------- #
def embedding_dim(cardinality: int, max_dim: int) -> int:
    """Embedding size: half the cardinality, capped at ``max_dim``."""
    return int(max(1, min(max_dim, (cardinality + 1) // 2)))


class EmbeddingNet(nn.Module):
    """Category embeddings + numeric variables -> MLP -> logit.

    Module-level class (not a local one): the trained networks must be
    serialisable with ``pickle`` (joblib, search workers, MLflow).
    """

    def __init__(self, cardinalities: list[int], emb_dims: list[int], n_num: int,
                 hidden_layers: Iterable[int], dropout: float) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(c, d) for c, d in zip(cardinalities, emb_dims)])
        layers: list[nn.Module] = []
        width = sum(emb_dims) + n_num
        for h in hidden_layers:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        parts = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)] + [x_num]
        return self.mlp(torch.cat(parts, dim=1)).squeeze(1)


class EmbeddingMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLP with category embeddings (Guo & Berkhahn, 2016), in PyTorch.

    - Categories (text columns): one index per level seen at fit time, 0 for an
      unknown level; each variable has its own learned embedding.
    - Numeric variables (ordinal codes, age): standardised with the statistics
      of the training part.
    - Early stopping: the last ``validation_fraction`` rows of the training set
      in ``PolicyNumber`` order are used to choose the number of epochs on the
      PR-AUC. This order follows the years but is NOT chronological within a
      year (month/PolicyNumber correlation ≈ 0.08 in 1994): this validation set
      spans the 12 months of the last training year. With ``refit_full``, each
      network is then retrained on the whole training set for that number of
      epochs: the validation rows are not lost for learning.
    - ``n_seeds`` networks (seeds ``random_state + i``) are averaged: a single
      network varies too much from one initialisation to the next with 700
      frauds.
    - CPU, one thread (training and inference, see ``torch_single_thread``):
      two fits give the same scores.
    - ``record_history`` ("Neural Networks" extension): if ``True``, fills
      ``history_`` with, for each seed and each epoch of the early-stopping
      phase (the one that has a validation set), the mean training loss, the
      validation loss, the validation PR-AUC and ROC-AUC, the gradient norm
      (mean and max over the epoch) and the mean predicted probability on the
      validation set. This tracking only READS the state of the network: it
      consumes no random draw and changes no computation. With ``False``
      (default), the scores are byte-identical to the v2 results.
    - ``min_epochs`` / ``early_stopping_metric`` ("Neural Networks" extension):
      early-stopping settings used by the diary experiments. ``min_epochs``
      (default 0): while the epoch is strictly lower than ``min_epochs``,
      neither the best epoch nor the patience is updated (warm-up phase) —
      useful when the validation PR-AUC has a very early noise peak.
      ``early_stopping_metric`` (default ``"pr_auc"``): criterion used to select
      the epoch, ``"pr_auc"`` (highest) or ``"loss"`` (lowest validation loss).
      AT THE DEFAULTS (``min_epochs=0``, ``"pr_auc"``), the loop is
      byte-identical to the v2 behaviour: ``epoch < 0`` is always false and the
      selected score remains the PR-AUC.
    """

    def __init__(self, hidden_layers: Iterable[int] = (128, 64), max_embedding_dim: int = 8,
                 dropout: float = 0.2, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5, batch_size: int = 256, pos_weight: float = 1.0,
                 max_epochs: int = 200, patience: int = 15, validation_fraction: float = 0.15,
                 min_epochs: int = 0, early_stopping_metric: str = "pr_auc",
                 refit_full: bool = True, n_seeds: int = 5, record_history: bool = False,
                 random_state: int = eda.RANDOM_STATE):
        self.hidden_layers = hidden_layers
        self.max_embedding_dim = max_embedding_dim
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.min_epochs = min_epochs
        self.early_stopping_metric = early_stopping_metric
        self.refit_full = refit_full
        self.n_seeds = n_seeds
        self.record_history = record_history
        self.random_state = random_state

    # ---- encoding -------------------------------------------------------- #
    def _encode(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = _frame(X)[list(self.feature_names_in_)]
        cat = np.zeros((len(X), len(self.cat_cols_)), dtype=np.int64)
        for k, c in enumerate(self.cat_cols_):
            vocab = self.vocab_[c]
            cat[:, k] = [vocab.get(v, 0) for v in X[c].astype(object)]
        num = X[self.num_cols_].to_numpy(dtype=np.float32)
        num = (num - self.num_mean_) / self.num_std_
        return cat, np.nan_to_num(num, nan=0.0).astype(np.float32)

    # ---- training -------------------------------------------------------- #
    def _train_one(self, seed: int, cat: np.ndarray, num: np.ndarray, y: np.ndarray,
                   epochs: int, val: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                   record: bool = False) -> tuple[Any, int, list[dict[str, float]]]:
        """Trains one network; with ``val``, keeps the best epoch (PR-AUC).

        With ``record`` (and ``val``), also returns a per-epoch history. The
        tracking only reads losses and gradients: it consumes no random draw,
        so the trained network is identical to ``record=False``.
        """
        torch.manual_seed(seed)
        net = EmbeddingNet(self.cardinalities_, self.emb_dims_, len(self.num_cols_),
                           self.hidden_layers, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(self.pos_weight)))
        x_cat, x_num = torch.from_numpy(cat), torch.from_numpy(num)
        target = torch.from_numpy(y.astype(np.float32))
        gen = torch.Generator().manual_seed(seed)
        best_ap, best_epoch, best_state, waited = -np.inf, epochs, None, 0
        history: list[dict[str, float]] = []
        for epoch in range(1, epochs + 1):
            net.train()
            batch_losses: list[float] = []
            grad_norms: list[float] = []
            for idx in torch.randperm(len(target), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(x_cat[idx], x_num[idx]), target[idx])
                loss.backward()
                if record:                       # pure reads, before the optimiser step
                    batch_losses.append(float(loss.item()))
                    grad_norms.append(self._grad_norm(net))
                opt.step()
            if val is None:
                continue
            val_logits = self._logits(net, val[0], val[1])
            ap = average_precision_score(val[2], val_logits)
            if record:
                history.append(self._epoch_record(seed, epoch, batch_losses, grad_norms,
                                                   val_logits, val[2], loss_fn, ap))
            if epoch < self.min_epochs:          # warm-up: no selection, no patience
                continue
            score = ap                           # default: PR-AUC (higher = better)
            if self.early_stopping_metric == "loss":
                with torch.no_grad():            # validation loss (lower = better)
                    score = -float(loss_fn(
                        torch.from_numpy(np.asarray(val_logits, dtype=np.float32)),
                        torch.from_numpy(np.asarray(val[2], dtype=np.float32))).item())
            if score > best_ap:
                best_ap, best_epoch, waited = score, epoch, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, best_epoch, history

    @staticmethod
    def _grad_norm(net: Any) -> float:
        """Global L2 norm of the current gradients (read only, no gradient)."""
        total = 0.0
        for p in net.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().norm().item()) ** 2
        return float(np.sqrt(total))

    @staticmethod
    def _epoch_record(seed: int, epoch: int, batch_losses: list[float],
                      grad_norms: list[float], val_logits: np.ndarray, val_y: np.ndarray,
                      loss_fn: Any, ap: float) -> dict[str, float]:
        """One history row: losses, AUCs, gradients, mean probability (validation)."""
        with torch.no_grad():
            val_loss = float(loss_fn(torch.from_numpy(np.asarray(val_logits, dtype=np.float32)),
                                     torch.from_numpy(np.asarray(val_y, dtype=np.float32))).item())
        proba = 1.0 / (1.0 + np.exp(-np.asarray(val_logits, dtype=float)))
        return {"seed": int(seed), "epoch": int(epoch),
                "train_loss": float(np.mean(batch_losses)) if batch_losses else float("nan"),
                "val_loss": val_loss,
                "val_pr_auc": float(ap),
                "val_roc_auc": float(roc_auc_score(val_y, val_logits)),
                "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else float("nan"),
                "grad_norm_max": float(np.max(grad_norms)) if grad_norms else float("nan"),
                "val_mean_proba": float(proba.mean())}

    @staticmethod
    def _logits(net: Any, cat: np.ndarray, num: np.ndarray) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return net(torch.from_numpy(cat), torch.from_numpy(num)).numpy()

    def fit(self, X: pd.DataFrame, y: Any) -> "EmbeddingMLPClassifier":
        X = _frame(X)
        y = np.asarray(y).astype(int)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([0, 1])
        self.cat_cols_ = categorical_columns(X)
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_]

        n_val = int(np.ceil(self.validation_fraction * len(X)))
        fit_part = slice(0, len(X) - n_val)
        # Vocabulary and standardisation learned on the training part only.
        self.vocab_ = {c: {v: i + 1 for i, v in enumerate(sorted(X[c].iloc[fit_part]
                                                                  .astype(object).unique()))}
                       for c in self.cat_cols_}
        self.cardinalities_ = [len(self.vocab_[c]) + 1 for c in self.cat_cols_]
        self.emb_dims_ = [embedding_dim(c, self.max_embedding_dim) for c in self.cardinalities_]
        num = X[self.num_cols_].iloc[fit_part].to_numpy(dtype=np.float32)
        self.num_mean_ = np.nanmean(num, axis=0)
        std = np.nanstd(num, axis=0)
        self.num_std_ = np.where(std > 0, std, 1.0).astype(np.float32)
        cat_all, num_all = self._encode(X)
        val = (cat_all[-n_val:], num_all[-n_val:], y[-n_val:])
        assert val[2].sum() > 0, "no fraud in the validation part"

        with torch_single_thread():
            self.nets_, self.best_epochs_, self.history_ = [], [], []
            for i in range(self.n_seeds):
                seed = self.random_state + i
                net, epoch, hist = self._train_one(seed, cat_all[fit_part], num_all[fit_part],
                                                   y[fit_part], self.max_epochs, val,
                                                   record=self.record_history)
                if self.refit_full:              # refit on the whole training set: no validation
                    net, _, _ = self._train_one(seed, cat_all, num_all, y, epoch, None)
                self.nets_.append(net)
                self.best_epochs_.append(epoch)
                self.history_.extend(hist)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "nets_")
        cat, num = self._encode(X)
        with torch_single_thread():
            logits = np.mean([self._logits(net, cat, num) for net in self.nets_], axis=0)
        p = 1.0 / (1.0 + np.exp(-logits.astype(float)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Ensemble with a fixed composition
# --------------------------------------------------------------------------- #
class RankAverageClassifier(ClassifierMixin, BaseEstimator):
    """Mean of the ranks of several models, each with its own hyperparameters.

    The score scales of the members are not comparable (class weighting,
    logits, probabilities). Each score is therefore replaced by its relative
    rank, the member's empirical distribution function over its training
    scores, and the ranks are then averaged. This transformation is increasing
    for each member and does not depend on the scored batch: a single row gets
    the same score as within a batch (contract of the block 4 API).
    """

    def __init__(self, estimators: list[tuple[str, Any]] | None = None):
        self.estimators = estimators

    def fit(self, X: pd.DataFrame, y: Any, n_synthetic: int = 0) -> "RankAverageClassifier":
        """``n_synthetic`` (SMOTE-NC ablation): number of synthetic rows at the
        top of the training set. Each member receives them through
        ``fit_resampled``, and the reference ranks only cover the real rows."""
        assert self.estimators, "empty ensemble"
        self.classes_ = np.array([0, 1])
        self.estimators_, self.reference_scores_ = [], []
        real = X.iloc[n_synthetic:]
        for name, est in self.estimators:
            fitted = fit_resampled(clone(est), X, y, n_synthetic)
            self.estimators_.append((name, fitted))
            self.reference_scores_.append(np.sort(fitted.predict_proba(real)[:, 1]))
        return self

    def member_ranks(self, X: pd.DataFrame) -> np.ndarray:
        """Relative rank (in [0, 1]) of each row for each member."""
        check_is_fitted(self, "estimators_")
        cols = []
        for (_, est), ref in zip(self.estimators_, self.reference_scores_):
            s = est.predict_proba(X)[:, 1]
            cols.append(np.searchsorted(ref, s, side="right") / len(ref))
        return np.column_stack(cols)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.member_ranks(X).mean(axis=1)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# SMOTE-NC ablation: resampling of the training set only
# --------------------------------------------------------------------------- #
INDICATOR_PREFIX = "missingindicator_"


class StageASMOTENC(BaseEstimator):
    """SMOTE-NC (Chawla et al., 2002) on the output of stage A.

    - Categorical for SMOTE-NC: the text columns (nominal, crosses) and the
      missing indicators (0/1). Continuous: ordinal codes and age.
    - An ordinal code interpolated between two neighbours (e.g. 2.37) is snapped
      to the nearest value observed in the training set: the synthetic row keeps
      a level that exists (including after rare levels are merged).
    - The synthetic rows are placed AT THE TOP, before the oldest ones, and the
      real rows keep their order (``PolicyNumber``) at the end. An estimator
      that validates on the end of its training set (the neural network)
      therefore validates on real rows, never on synthetic frauds.
    - Same dtype schema in the output as in the input (stage B selects its
      columns by dtype).
    """

    def __init__(self, sampling_strategy: float | str = 1.0, k_neighbors: int = 5,
                 random_state: int = eda.RANDOM_STATE):
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, np.ndarray]:
        from imblearn.over_sampling import SMOTENC

        X = _frame(X).reset_index(drop=True)
        y = np.asarray(y).astype(int)
        text_cols = categorical_columns(X)
        cat_cols = text_cols + [c for c in X.columns if c.startswith(INDICATOR_PREFIX)]
        X_in = X.copy()
        for c in text_cols:
            X_in[c] = X_in[c].astype(object)
        sampler = SMOTENC(categorical_features=[X.columns.get_loc(c) for c in cat_cols],
                          sampling_strategy=self.sampling_strategy,
                          k_neighbors=self.k_neighbors, random_state=self.random_state)
        X_res, y_res = sampler.fit_resample(X_in, y)
        n = len(X)
        # imblearn returns the original rows, unchanged, then the synthetic ones.
        assert np.array_equal(np.asarray(y_res[:n]), y), "unexpected SMOTE-NC output order"
        synth = pd.DataFrame(X_res).iloc[n:].reset_index(drop=True)
        synth.columns = X.columns
        for c in X.columns:
            if c in eda.ORDINAL_ORDERS:
                observed = np.unique(X[c].to_numpy(dtype=float))
                values = synth[c].to_numpy(dtype=float)
                synth[c] = observed[np.abs(values[:, None] - observed[None, :]).argmin(axis=1)]
        synth = synth.astype(X.dtypes.to_dict())
        self.n_synthetic_ = len(synth)
        X_out = pd.concat([synth, X], ignore_index=True)
        y_out = np.concatenate([np.asarray(y_res[n:]).astype(int), y])
        return X_out, y_out


def real_validation_bags(y: Any, n_synthetic: int, outer_bags: int, validation_size: float,
                         random_state: int | None) -> np.ndarray:
    """EBM bags when the training set is resampled (synthetic rows at the top).

    The synthetic rows are always in training (+1). The early-stopping
    validation set is drawn, for each bag, from the REAL rows only, stratified
    by class, in the same proportion as the EBM (``validation_size``).
    Otherwise the EBM would validate on synthetic frauds, which are easy to
    predict, and early stopping would almost never trigger.
    """
    y = np.asarray(y)
    bags = np.ones((len(y), outer_bags), dtype=np.int8)
    real = np.arange(n_synthetic, len(y))
    rng = np.random.default_rng(eda.RANDOM_STATE if random_state is None else random_state)
    for b in range(outer_bags):
        for cls in np.unique(y[real]):
            idx = real[y[real] == cls]
            k = int(round(validation_size * len(idx)))
            bags[rng.choice(idx, size=k, replace=False), b] = -1
    return bags


def fit_resampled(estimator: Any, X: pd.DataFrame, y: Any, n_synthetic: int) -> Any:
    """Fit on a training set whose first ``n_synthetic`` rows are synthetic.

    - EBM: internal validation on the real rows (``real_validation_bags``);
    - ensemble: passed on to each member, reference ranks on the real rows;
    - others: ordinary fit. The network already validates on the end of the
      training set, which is real.
    Without any synthetic row, this is exactly ``estimator.fit(X, y)``.
    """
    if n_synthetic and isinstance(estimator, ExplainableBoostingClassifier):
        bags = real_validation_bags(y, n_synthetic, estimator.outer_bags,
                                    estimator.validation_size, estimator.random_state)
        return estimator.fit(X, y, bags=bags)
    if isinstance(estimator, RankAverageClassifier):
        return estimator.fit(X, y, n_synthetic=n_synthetic)
    return estimator.fit(X, y)


def _inner_has(name: str):
    return lambda self: hasattr(self.estimator, name)


class ResampledClassifier(ClassifierMixin, BaseEstimator):
    """Resamples the training set at ``fit`` time only, then trains the estimator.

    At scoring time no row is added: the model scores the real rows. In a CV,
    only the training part of each fold is resampled; the validation fold and
    the holdout stay untouched.
    """

    def __init__(self, estimator: Any = None, sampler: Any = None):
        self.estimator = estimator
        self.sampler = sampler

    def fit(self, X: pd.DataFrame, y: Any) -> "ResampledClassifier":
        sampler = clone(self.sampler)
        X_res, y_res = sampler.fit_resample(X, y)
        self.sampler_ = sampler
        est = clone(self.estimator)
        n_syn = getattr(sampler, "n_synthetic_", 0)
        # A pipeline (stage B + estimator) has neither EBM nor ensemble: ordinary fit.
        self.estimator_ = (est.fit(X_res, y_res) if isinstance(est, Pipeline)
                           else fit_resampled(est, X_res, y_res, n_syn))
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    @available_if(_inner_has("predict_proba"))
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    @available_if(_inner_has("decision_function"))
    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.decision_function(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)
