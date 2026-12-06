"""Extension « Neural Networks » — journal d'expériences reproductible.

Ce module N'intervient PAS dans la sélection v2 / bloc 4. Il construit le
matériel du journal d'expériences du bloc 5 : un MLP de départ, puis une suite
d'expériences contrôlées (une seule chose change à la fois), chacune
instrumentée époque par époque.

Garde-fous (RÈGLES de l'extension) :
- 1996 n'est JAMAIS utilisé : toutes les expériences tournent sur le split
  « pseudo » (apprentissage 1994, évaluation 1995) ; la confirmation finale
  tourne sur la CV ancrée restreinte à <= 1995. ``assert_no_1996`` vérifie
  chaque cadre de données qui entre dans une expérience (et un test échoue si
  une ligne de 1996 s'y glisse).
- Prétraitement partagé : étage A (``features.build_clean_stage``) commun, puis
  étage B « one-hot » (MLP tabulaire) ou « native » (embeddings). Rien n'est
  réimplémenté.
- Déterminisme : seeds fixées, CPU, un seul thread torch
  (``estimators.torch_single_thread``).
- Chaque chiffre des rapports vient d'un fichier calculé (``reports/nn/results``),
  jamais recopié à la main. ``experiments_results.md`` est RÉGÉNÉRÉ ; les champs
  Observation / Résultat sont remplis depuis les CSV, les champs Hypothèse /
  Action / Conclusion restent « À RÉDIGER » (c'est le travail du coéquipier).

Usage :
    python src/nn_experiments.py --exp E0        # une expérience
    python src/nn_experiments.py --exp all       # E0..E4 + confirmation finale
    python src/nn_experiments.py --exp all --smoke   # version rapide (CI)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import json  # noqa: E402
import warnings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin, clone  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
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
FEATURE_SET = "fs_basepolicy"               # feature set de référence (comme au déploiement)
MLFLOW_EXPERIMENT = "nn-extension"

RESULTS_DIR = PROJECT_ROOT / "reports" / "nn" / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "nn" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "nn" / "experiments_results.md"

# Colonnes de l'historique par époque (identiques à EmbeddingMLPClassifier).
HISTORY_COLS = ["seed", "epoch", "train_loss", "val_loss", "val_pr_auc", "val_roc_auc",
                "grad_norm_mean", "grad_norm_max", "val_mean_proba"]

TODO = "À RÉDIGER (bloc 5 — journal)"


# --------------------------------------------------------------------------- #
# MLP tabulaire « nu » (sans embeddings) au format scikit-learn
# --------------------------------------------------------------------------- #
class PlainNet(nn.Module):
    """MLP dense : entrée one-hot standardisée -> couches ReLU -> logit.

    Au niveau du module (et non locale) pour pouvoir être picklé (MLflow).
    """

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
    """MLP tabulaire « nu » : pendant one-hot de ``EmbeddingMLPClassifier``.

    Même contrat scikit-learn (``fit`` / ``predict_proba[:, 1]``) et même
    instrumentation (``history_`` par seed et par époque, mêmes colonnes). La
    seule différence de fond avec l'estimateur déployé est la représentation des
    catégories : ici une matrice dense déjà encodée en one-hot et standardisée
    (étage B « one-hot »), là des embeddings appris sur les catégories natives.

    - ``early_stopping`` : si ``True``, choisit l'époque sur la PR-AUC de la
      validation (fin temporelle du train, ``validation_fraction``) et restaure
      les poids de la meilleure. Si ``False`` (MLP de départ E0), entraîne
      exactement ``max_epochs`` époques et garde les poids finaux — on observe
      alors le surapprentissage dans ``history_``.
    - ``refit_full`` : réentraîne sur tout le train après avoir fixé l'époque.
      ``False`` par défaut ici : le modèle noté est exactement celui dont on
      trace les courbes.
    - ``n_seeds`` réseaux moyennés (moyenne des logits).

    ``record_history`` ne fait que LIRE l'état du réseau (pertes, gradients,
    scores de validation) : il ne consomme aucun tirage aléatoire.
    """

    def __init__(self, hidden_layers: Iterable[int] = (64,), dropout: float = 0.0,
                 learning_rate: float = 1e-3, weight_decay: float = 0.0,
                 batch_size: int = 256, pos_weight: float = 1.0, max_epochs: int = 100,
                 early_stopping: bool = False, patience: int = 15,
                 validation_fraction: float = 0.15, refit_full: bool = False,
                 n_seeds: int = 1, record_history: bool = False,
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
        self.refit_full = refit_full
        self.n_seeds = n_seeds
        self.record_history = record_history
        self.random_state = random_state

    # ---- entrée ---------------------------------------------------------- #
    @staticmethod
    def _matrix(X: Any) -> np.ndarray:
        """Matrice dense float32 : sortie de l'étage B « one-hot »."""
        arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        return np.ascontiguousarray(arr, dtype=np.float32)

    # ---- apprentissage --------------------------------------------------- #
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
                if record:                           # lectures pures, avant le pas d'optim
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
            if self.early_stopping:
                if ap > best_ap:
                    best_ap, best_epoch, waited = ap, epoch, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
            else:
                best_epoch = epoch                   # on garde les poids finaux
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
        assert val[1].sum() > 0, "aucune fraude dans la partie validation"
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
# Données — garde-fou 1996
# --------------------------------------------------------------------------- #
def assert_no_1996(df: pd.DataFrame, cfg: dict[str, Any], where: str) -> None:
    """Échoue si une ligne de 1996 entre dans une expérience."""
    year_col = cfg["split"]["year_col"]
    forbidden = set(cfg["split"]["test_years"])          # [1996]
    present = sorted(set(df[year_col].unique()))
    leaked = forbidden.intersection(present)
    assert not leaked, f"{where} : années interdites présentes {sorted(leaked)} (1996 ne doit jamais entrer)"
    assert int(df[year_col].max()) <= 1995, f"{where} : année max {int(df[year_col].max())} > 1995"


def load_pseudo_split(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series,
                                                    pd.DataFrame, pd.Series]:
    """Split « pseudo » : apprentissage 1994, évaluation 1995. Jamais 1996."""
    train, test = F.temporal_split(F.load_model_frame(), cfg, pseudo=True)
    assert_no_1996(train, cfg, "pseudo-train")
    assert_no_1996(test, cfg, "pseudo-eval")
    Xtr, ytr = F.split_xy(train)
    Xte, yte = F.split_xy(test)
    return Xtr, ytr, Xte, yte


def load_cv_frame(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Cadre de la CV ancrée (<= 1995) : on ne garde QUE le train (1994-95)."""
    train, _ = F.temporal_split(F.load_model_frame(), cfg, pseudo=False)
    assert_no_1996(train, cfg, "cv-frame")
    return F.split_xy(train)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def plain_pipeline(columns: Iterable[str], cfg: dict[str, Any], params: dict[str, Any],
                   record_history: bool = True) -> Pipeline:
    """Étage A + one-hot standardisé + MLP nu (consomme une matrice dense)."""
    prep = F.build_two_stage("onehot", columns, cfg, FEATURE_SET)
    clf = PlainMLPClassifier(random_state=eda.RANDOM_STATE, record_history=record_history,
                             **params)
    return Pipeline([("prep", prep), ("clf", clf)])


def embedding_pipeline(columns: Iterable[str], cfg: dict[str, Any], params: dict[str, Any],
                       record_history: bool = True) -> Pipeline:
    """Étage A natif + MLP à embeddings (l'estimateur déployé), paramétré."""
    pipe = M.build_pipeline("mlp", columns, cfg, FEATURE_SET)
    overrides = {f"clf__{k}": v for k, v in params.items()}
    overrides["clf__record_history"] = record_history
    pipe.set_params(**overrides)
    return pipe


def fit_score(pipe: Pipeline, Xtr: pd.DataFrame, ytr: pd.Series,
              Xte: pd.DataFrame, yte: pd.Series) -> dict[str, Any]:
    """Entraîne, note 1995, et lit l'historique instrumenté de l'estimateur."""
    pipe.fit(Xtr, ytr)
    scores = M.raw_scores(pipe, Xte)
    clf = pipe.named_steps["clf"]
    history = pd.DataFrame(clf.history_, columns=HISTORY_COLS)
    return {
        "test_pr_auc": float(average_precision_score(yte, scores)),
        "test_roc_auc": float(roc_auc_score(yte, scores)),
        "best_epochs": list(getattr(clf, "best_epochs_", [])),
        "history": history,
    }


# --------------------------------------------------------------------------- #
# Définition des expériences (une seule chose change par expérience)
# --------------------------------------------------------------------------- #
# MLP de départ (E0) : [64] ReLU, Adam, lr 1e-3, batch 256, pos_weight 1,
# dropout 0, weight_decay 0, 100 époques FIXES (pas d'arrêt précoce), 1 réseau.
STARTER = dict(hidden_layers=[64], dropout=0.0, weight_decay=0.0, learning_rate=1e-3,
               batch_size=256, pos_weight=1.0, max_epochs=100, early_stopping=False,
               patience=15, validation_fraction=0.15, refit_full=False, n_seeds=1)

# Config régularisée « raisonnable » (fin de E2), base de E3 et E4.
REGULARIZED = {**STARTER, "early_stopping": True, "dropout": 0.3, "weight_decay": 1e-4}


def smoke_overrides(params: dict[str, Any]) -> dict[str, Any]:
    """Version rapide (CI) : peu d'époques, 2 seeds au plus."""
    out = dict(params)
    out["max_epochs"] = min(out["max_epochs"], 5)
    out["patience"] = min(out.get("patience", 15), 2)
    out["n_seeds"] = min(out.get("n_seeds", 1), 2)
    return out


def experiment_variants(exp: str, ytr: pd.Series) -> list[dict[str, Any]]:
    """Variantes d'une expérience : (nom, modèle, params, ce qui change)."""
    ratio = M.neg_pos_ratio(ytr)                      # n_neg / n_pos (~ 15.7)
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
        emb = {k: v for k, v in REGULARIZED.items() if k != "early_stopping"}
        emb["max_embedding_dim"] = 8                  # embeddings : seul paramètre en plus
        return [
            dict(variant="one-hot", model="plain", params=REGULARIZED,
                 changed="catégories en one-hot (MLP tabulaire nu)"),
            dict(variant="embeddings", model="embedding", params=emb,
                 changed="catégories en embeddings appris (estimateur déployé)"),
        ]
    if exp == "E4":
        return [
            dict(variant="1_reseau", model="plain", params={**REGULARIZED, "n_seeds": 1},
                 changed="1 réseau (une seule initialisation)"),
            dict(variant="moyenne_5_reseaux", model="plain",
                 params={**REGULARIZED, "n_seeds": 5},
                 changed="moyenne de 5 réseaux (5 seeds)"),
        ]
    raise ValueError(f"expérience inconnue : {exp}")


# --------------------------------------------------------------------------- #
# Exécution d'une expérience
# --------------------------------------------------------------------------- #
def summarize_variant(spec: dict[str, Any], scored: dict[str, Any]) -> dict[str, Any]:
    """Une ligne de résumé : métriques 1995 + repères de surapprentissage."""
    hist = scored["history"]
    params = spec["params"]
    peak = final = float("nan")
    if not hist.empty:
        per_epoch = hist.groupby("epoch")["val_pr_auc"].mean()   # moyenne des seeds
        peak = float(per_epoch.max())
        final = float(per_epoch.loc[per_epoch.index.max()])
    return {
        "experiment": spec["experiment"],
        "variant": spec["variant"],
        "model": spec["model"],
        "changed": spec["changed"],
        "test_pr_auc": scored["test_pr_auc"],
        "test_roc_auc": scored["test_roc_auc"],
        "val_pr_auc_peak": peak,
        "val_pr_auc_final": final,
        "overfit_gap": peak - final,
        "best_epoch_mean": float(np.mean(scored["best_epochs"])) if scored["best_epochs"] else float("nan"),
        "n_seeds": params.get("n_seeds", 1),
        "pos_weight": params.get("pos_weight", 1.0),
        "dropout": params.get("dropout", 0.0),
        "weight_decay": params.get("weight_decay", 0.0),
        "early_stopping": params.get("early_stopping", False),
        "max_epochs": params.get("max_epochs"),
        "hidden_layers": str(params.get("hidden_layers")),
    }


def run_experiment(exp: str, cfg: dict[str, Any], frames: tuple, smoke: bool) -> pd.DataFrame:
    """Entraîne chaque variante, écrit history/summary CSV, trace une figure."""
    Xtr, ytr, Xte, yte = frames
    variants = experiment_variants(exp, ytr)
    histories, summaries = [], []
    for spec in variants:
        spec["experiment"] = exp
        params = smoke_overrides(spec["params"]) if smoke else spec["params"]
        build = plain_pipeline if spec["model"] == "plain" else embedding_pipeline
        pipe = build(Xtr.columns, cfg, params, record_history=True)
        scored = fit_score(pipe, Xtr, ytr, Xte, yte)
        hist = scored["history"].copy()
        hist.insert(0, "variant", spec["variant"])
        histories.append(hist)
        summaries.append(summarize_variant(spec, scored))
        print(f"[{exp}] {spec['variant']:<28} "
              f"PR-AUC(1995)={scored['test_pr_auc']:.4f}  ROC-AUC={scored['test_roc_auc']:.4f}")
        _log_mlflow(exp, spec, scored, smoke)

    history_df = pd.concat(histories, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(RESULTS_DIR / f"{exp}_history.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / f"{exp}_summary.csv", index=False)
    plot_experiment(exp, history_df)
    return summary_df


def plot_experiment(exp: str, history: pd.DataFrame) -> None:
    """Courbes d'apprentissage : perte train/val et PR-AUC de validation."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    variants = list(dict.fromkeys(history["variant"]))
    fig, (ax_loss, ax_ap) = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, v in enumerate(variants):
        sub = history[history["variant"] == v].groupby("epoch").mean(numeric_only=True)
        color = cmap(i % 10)
        ax_loss.plot(sub.index, sub["train_loss"], color=color, lw=1.6, label=f"{v} — train")
        ax_loss.plot(sub.index, sub["val_loss"], color=color, lw=1.2, ls="--",
                     label=f"{v} — val")
        ax_ap.plot(sub.index, sub["val_pr_auc"], color=color, lw=1.6, label=v)
    ax_loss.set_title(f"{exp} — perte (train —, val --)")
    ax_loss.set_xlabel("époque"); ax_loss.set_ylabel("BCE pondérée")
    ax_ap.set_title(f"{exp} — PR-AUC de validation")
    ax_ap.set_xlabel("époque"); ax_ap.set_ylabel("PR-AUC (val)")
    ax_ap.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{exp}.png", dpi=130)
    plt.close(fig)


def _log_mlflow(exp: str, spec: dict[str, Any], scored: dict[str, Any], smoke: bool) -> None:
    """Journalise une variante dans l'expérience MLflow « nn-extension ».

    Jamais bloquant : les CSV restent la source de vérité des rapports.
    """
    try:
        import mlflow
        cfg = F.load_config(CONFIG_PATH)
        mlflow.set_tracking_uri(_tracking_uri(cfg))
        name = MLFLOW_EXPERIMENT + ("-smoke" if smoke else "")
        mlflow.set_experiment(name)
        with mlflow.start_run(run_name=f"{exp}:{spec['variant']}"):
            mlflow.set_tags({"experiment": exp, "variant": spec["variant"],
                             "model": spec["model"], "changed": spec["changed"]})
            mlflow.log_params({k: ("None" if v is None else v) for k, v in spec["params"].items()})
            mlflow.log_metrics({"test_pr_auc": scored["test_pr_auc"],
                                "test_roc_auc": scored["test_roc_auc"]})
    except Exception as err:                             # noqa: BLE001
        warnings.warn(f"MLflow non journalisé ({exp}:{spec['variant']}) : {err}")


def _tracking_uri(cfg: dict[str, Any]) -> str:
    uri = cfg["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        return prefix + str(PROJECT_ROOT / uri[len(prefix):])
    return uri


# --------------------------------------------------------------------------- #
# Confirmation finale : config retenue (v2) dans la CV ancrée (<= 1995)
# --------------------------------------------------------------------------- #
def retained_mlp_params() -> dict[str, Any]:
    """Hyperparamètres retenus du MLP en v2 (reports/v2/results/best_params.json)."""
    path = PROJECT_ROOT / "reports" / "v2" / "results" / "best_params.json"
    best = json.loads(path.read_text(encoding="utf-8"))
    key = f"mlp__{FEATURE_SET}"
    return M.strip_prefix(best[key])


def run_final_confirmation(cfg: dict[str, Any], smoke: bool) -> pd.DataFrame:
    """Config retenue, instrumentée, dans la CV ancrée restreinte à <= 1995.

    Confirme que l'instrumentation tourne dans le pipeline réel : on enregistre
    ``history_`` pour chaque fold et on note la PR-AUC du fold. 1996 n'entre
    jamais (``load_cv_frame`` ne garde que 1994-95).
    """
    X, y = load_cv_frame(cfg)
    params = retained_mlp_params()
    if smoke:
        params = {**params, "max_epochs": 5, "n_seeds": 2, "patience": 2}
    splitter = E.make_splitter(cfg)
    histories, rows = [], []
    for fold, (tr, va) in enumerate(splitter.split(X), start=1):
        pipe = embedding_pipeline(X.columns, cfg, params, record_history=True)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        scores = M.raw_scores(pipe, X.iloc[va])
        ap = float(average_precision_score(y.iloc[va], scores))
        hist = pd.DataFrame(pipe.named_steps["clf"].history_, columns=HISTORY_COLS)
        hist.insert(0, "fold", fold)
        histories.append(hist)
        rows.append({"fold": fold, "n_train": len(tr), "n_val": len(va),
                     "val_pr_auc": ap,
                     "val_roc_auc": float(roc_auc_score(y.iloc[va], scores))})
        print(f"[final] fold {fold}  PR-AUC={ap:.4f}  (n_train={len(tr)}, n_val={len(va)})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, ignore_index=True).to_csv(RESULTS_DIR / "final_history.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "final_summary.csv", index=False)
    return summary


# --------------------------------------------------------------------------- #
# Rapport auto-généré (chiffres lus dans les CSV)
# --------------------------------------------------------------------------- #
EXPERIMENT_TITLES = {
    "E0": "E0 — MLP de départ (mise en évidence du surapprentissage)",
    "E1": "E1 — Déséquilibre des classes (pos_weight)",
    "E2": "E2 — Régularisation (arrêt précoce, dropout, weight decay)",
    "E3": "E3 — Représentation des catégories (one-hot vs embeddings)",
    "E4": "E4 — Variance des réseaux (1 réseau vs moyenne de 5)",
}

OBSERVATIONS = {
    "E0": "Sans régularisation ni arrêt précoce, la perte d'apprentissage et la "
          "PR-AUC de validation sont suivies époque par époque sur 100 époques.",
    "E1": "À architecture et régularisation constantes, seul pos_weight change "
          "(1, sqrt(neg/pos), neg/pos). On lit l'effet sur la PR-AUC de 1995 et "
          "sur la probabilité moyenne prédite.",
    "E2": "On part du MLP de départ et on ajoute une régularisation à la fois : "
          "arrêt précoce, puis dropout 0.3, puis weight_decay 1e-4.",
    "E3": "Même protocole d'entraînement ; seule la représentation des catégories "
          "change (one-hot standardisé vs embeddings appris).",
    "E4": "Même configuration ; on compare un seul réseau à la moyenne de 5 "
          "réseaux (5 initialisations).",
}


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "—"
        return str(int(x)) if x.is_integer() else f"{x:.4f}"
    return str(x)


def _summary_table(df: pd.DataFrame, cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def generate_report(experiments: list[str]) -> None:
    """Régénère experiments_results.md depuis les CSV (jamais de chiffre à la main)."""
    cols = ["variant", "changed", "test_pr_auc", "test_roc_auc",
            "val_pr_auc_peak", "val_pr_auc_final", "overfit_gap", "best_epoch_mean", "n_seeds"]
    parts = [
        "# Extension Neural Networks — résultats des expériences\n",
        "> Fichier **auto-généré** par `src/nn_experiments.py`. Chaque chiffre "
        "vient d'un CSV de `reports/nn/results/`. Aucune ligne de 1996 n'entre "
        "dans une expérience (split pseudo 1994→1995 ; confirmation finale en CV "
        "ancrée ≤ 1995). Les champs **Hypothèse / Action / Conclusion** sont à "
        "rédiger dans le journal (bloc 5) ; **Observation / Résultat** sont "
        "remplis automatiquement.\n",
        f"Métrique principale : PR-AUC sur 1995 (évaluation du split pseudo). "
        f"Figures : `reports/nn/figures/<exp>.png`.\n",
    ]
    for exp in experiments:
        summary_path = RESULTS_DIR / f"{exp}_summary.csv"
        if not summary_path.exists():
            continue
        df = pd.read_csv(summary_path)
        best = df.loc[df["test_pr_auc"].idxmax()]
        parts += [
            f"\n## {EXPERIMENT_TITLES.get(exp, exp)}\n",
            f"![{exp}](figures/{exp}.png)\n",
            f"**Observation.** {OBSERVATIONS.get(exp, '')}\n",
            f"**Hypothèse.** {TODO}\n",
            f"**Action.** {TODO}\n",
            "**Résultat** (source : `reports/nn/results/" + exp + "_summary.csv`)\n",
            _summary_table(df, cols),
            f"\nMeilleure variante sur 1995 : **{best['variant']}** "
            f"(PR-AUC = {best['test_pr_auc']:.4f}).\n",
            f"**Conclusion.** {TODO}\n",
        ]
    final_path = RESULTS_DIR / "final_summary.csv"
    if final_path.exists():
        fdf = pd.read_csv(final_path)
        parts += [
            "\n## Confirmation finale — config retenue (v2) en CV ancrée (≤ 1995)\n",
            "Les hyperparamètres retenus du MLP en v2 "
            "(`reports/v2/results/best_params.json`), instrumentés, tournent dans "
            "la CV ancrée. L'instrumentation fonctionne donc dans le pipeline réel ; "
            "`reports/nn/results/final_history.csv` contient l'historique par fold.\n",
            _summary_table(fdf, ["fold", "n_train", "n_val", "val_pr_auc", "val_roc_auc"]),
            f"\nPR-AUC moyenne sur les folds : **{fdf['val_pr_auc'].mean():.4f}** "
            f"(± {fdf['val_pr_auc'].std(ddof=1):.4f}).\n",
        ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(f"Rapport régénéré : {REPORT_PATH.relative_to(PROJECT_ROOT)}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
ALL_EXPERIMENTS = ["E0", "E1", "E2", "E3", "E4"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extension NN — expériences contrôlées.")
    parser.add_argument("--exp", default="all",
                        help="E0|E1|E2|E3|E4|final|all (défaut : all)")
    parser.add_argument("--smoke", action="store_true",
                        help="version rapide (peu d'époques, 2 seeds) pour la CI")
    parser.add_argument("--no-final", action="store_true",
                        help="avec --exp all, ne pas lancer la confirmation finale")
    args = parser.parse_args()

    np.random.seed(eda.RANDOM_STATE)
    torch.manual_seed(eda.RANDOM_STATE)
    cfg = F.load_config(CONFIG_PATH)

    if args.exp == "final":
        run_final_confirmation(cfg, args.smoke)
        generate_report(ALL_EXPERIMENTS)
        return

    experiments = ALL_EXPERIMENTS if args.exp == "all" else [args.exp]
    frames = load_pseudo_split(cfg)
    for exp in experiments:
        run_experiment(exp, cfg, frames, args.smoke)
    if args.exp == "all" and not args.no_final:
        run_final_confirmation(cfg, args.smoke)
    generate_report(ALL_EXPERIMENTS)


if __name__ == "__main__":
    main()
