"""Pretrain nanoTabPFN and apply it to the official expt_is_metal folds.

Model and training loop are the unmodified upstream code (automl/nanoTabPFN,
commit 6071eec). Its synthetic training tables have 150 rows and at most five
features, while we have 132 Magpie features, so several ways of feeding the
features are compared. Each fold picks one by validation ROC-AUC, using the same
inner split as our Transformer; only the picked one is scored on the test fold.

    python nano_tabpfn_expt_metal.py pretrain work/nanotabpfn
    python nano_tabpfn_expt_metal.py evaluate work/nanotabpfn OUTPUT_JSON PREDICTIONS
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
SEEDS = [5910, 5911, 5912]
METHODS = ["all-132", "top-5", "top-20", "pca-5", "groups-of-5"]
MODEL = dict(
    embedding_size=96,
    num_attention_heads=4,
    mlp_hidden_size=192,
    num_layers=3,
    num_outputs=2,
)


def load_upstream(work):
    sys.path.insert(0, str(work / "upstream"))
    import model
    import train

    return model, train


def pretrain(work):
    model_code, train_code = load_upstream(work)
    for seed in SEEDS:
        train_code.set_randomness_seed(seed)
        net = model_code.NanoTabPFNModel(**MODEL)
        prior = train_code.PriorDumpDataLoader(
            str(work / "300k_150x5_2.h5"), num_steps=2500, batch_size=32, device="cuda"
        )

        # The schedule-free optimiser only exposes its averaged weights while
        # evaluating, so the weights are saved inside the evaluation callback.
        def save_and_score(classifier):
            torch.save(classifier.model.state_dict(), work / f"nano-{seed}.pt")
            return train_code.eval(classifier)

        print(f"seed {seed}", flush=True)
        _, history = train_code.train(
            net, prior, lr=4e-3, steps_per_eval=100, eval_func=save_and_score
        )
        if len(history) != 25:
            raise SystemExit("Training stopped early")
        (work / f"nano-{seed}.json").write_text(json.dumps(history))


def views(method, x_fit, y_fit, x_new):
    """Feature tables for one method; everything is fitted on the context rows."""
    keep = x_fit.std(0) > 0
    x_fit, x_new = x_fit[:, keep], x_new[:, keep]
    if method == "all-132":
        return [(x_fit, x_new)]
    if method.startswith("top-"):
        best = np.argsort(-f_classif(x_fit, y_fit)[0], kind="stable")
        best = best[: int(method[4:])]
        return [(x_fit[:, best], x_new[:, best])]
    if method == "pca-5":
        pca = make_pipeline(StandardScaler(), PCA(5, random_state=0)).fit(x_fit)
        return [(pca.transform(x_fit), pca.transform(x_new))]
    # every feature used once, in random groups of five, probabilities averaged
    order = np.random.default_rng(0).permutation(x_fit.shape[1])
    groups = np.array_split(order, -(-len(order) // 5))
    return [(x_fit[:, g], x_new[:, g]) for g in groups]


def predict(net, model_code, tables, y_fit):
    total = 0
    for x_fit, x_new in tables:
        classifier = model_code.NanoTabPFNClassifier(net, "cuda")
        classifier.fit(x_fit, y_fit)
        total = total + classifier.predict_proba(x_new)[:, 1]
    return total / len(tables)


def scores(y, p):
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p > 0.5)),
    }


def evaluate(work, output, predictions):
    model_code, _ = load_upstream(work)
    nets, untrained = {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        untrained[seed] = model_code.NanoTabPFNModel(**MODEL).cuda().eval()
        nets[seed] = model_code.NanoTabPFNModel(**MODEL).cuda().eval()
        nets[seed].load_state_dict(torch.load(work / f"nano-{seed}.pt"))
    data = np.load(work / "features.npz")
    x, y, names = data["features"], data["targets"].astype(int), data["ids"]
    validation, picked = [], []
    for fold in range(5):
        split = np.load(HERE / f"work/neural-expt_is_metal/fold{fold}.npz")
        rows, held = split["ids"] - 1, split["is_val"]
        if not (y[rows] == split["y"]).all():
            raise SystemExit("Labels do not match the prepared fold")
        fit, val = rows[~held], rows[held]
        table = {}
        for method in METHODS:
            tables = views(method, x[fit], y[fit], x[val])
            table[method] = [
                scores(y[val], predict(nets[s], model_code, tables, y[fit]))["roc_auc"]
                for s in SEEDS
            ]
        validation.append(table)
        picked.append(max(METHODS, key=lambda m: np.mean(table[m])))
        print(
            fold,
            {m: round(float(np.mean(v)), 4) for m, v in table.items()},
            picked[-1],
            flush=True,
        )
    # choices are fixed above; the test folds are opened only from here on
    output.write_text(json.dumps({"picked": picked, "validation_roc_auc": validation}))
    folds, lines = [], ["material_id,fold,y_true,seed_5910,seed_5911,seed_5912,ensemble"]
    for fold, method in enumerate(picked):
        split = np.load(HERE / f"work/neural-expt_is_metal/fold{fold}.npz")
        rows = split["ids"] - 1
        test = np.setdiff1d(np.arange(len(y)), rows)
        tables = views(method, x[rows], y[rows], x[test])
        p = {s: predict(nets[s], model_code, tables, y[rows]) for s in SEEDS}
        mean = sum(p.values()) / len(SEEDS)
        blank = [predict(untrained[s], model_code, tables, y[rows]) for s in SEEDS]
        linear = np.mean(
            [
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
                .fit(a, y[rows])
                .predict_proba(b)[:, 1]
                for a, b in tables
            ],
            axis=0,
        )
        linear_all = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        linear_all.fit(x[rows], y[rows])
        forest = RandomForestClassifier(500, n_jobs=4, random_state=5910)
        forest.fit(x[rows], y[rows])
        folds.append(
            {
                "fold": fold,
                "n_context": len(rows),
                "n_test": len(test),
                "method": method,
                "nano_by_seed": {str(s): scores(y[test], p[s]) for s in SEEDS},
                "nano_ensemble": scores(y[test], mean),
                "untrained_by_seed": [scores(y[test], b) for b in blank],
                "logistic_same_input": scores(y[test], linear),
                "logistic_132": scores(
                    y[test], linear_all.predict_proba(x[test])[:, 1]
                ),
                "random_forest_132": scores(
                    y[test], forest.predict_proba(x[test])[:, 1]
                ),
            }
        )
        for i, row in enumerate(test):
            values = [*(p[s][i] for s in SEEDS), mean[i]]
            lines.append(
                f"{names[row]},{fold},{y[row]}," + ",".join(f"{v:.6f}" for v in values)
            )
    seed_means = {
        k: [np.mean([f["nano_by_seed"][str(s)][k] for f in folds]) for s in SEEDS]
        for k in ("roc_auc", "balanced_accuracy")
    }
    result = {
        "upstream": "automl/nanoTabPFN 6071eec58a1a3225854480125001d5a62e279f6d",
        "prior_sha256": "410707b2205cf3bb4d9587fb79a7778e9cd0f1101d8daee81226ba5d40c70823",
        "picked": picked,
        "validation_roc_auc": validation,
        "folds": folds,
        "summary": {
            "nano": {
                k: {"mean": float(np.mean(v)), "seed_sd": float(np.std(v, ddof=1))}
                for k, v in seed_means.items()
            },
            **{
                name: {
                    k: float(np.mean([f[name][k] for f in folds])) for k in seed_means
                }
                for name in (
                    "nano_ensemble",
                    "logistic_same_input",
                    "logistic_132",
                    "random_forest_132",
                )
            },
            "untrained": {
                k: float(np.mean([u[k] for f in folds for u in f["untrained_by_seed"]]))
                for k in seed_means
            },
        },
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    predictions.write_text("\n".join(lines) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    command, *paths = sys.argv[1:]
    {"pretrain": pretrain, "evaluate": evaluate}[command](*map(Path, paths))
