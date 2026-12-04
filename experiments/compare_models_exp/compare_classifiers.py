from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut, ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import catboost_compare_weights as base


ROOT = base.ROOT
FEATURES = base.FEATURES

SCENARIOS = {
    "original_9": [(i,) for i in base.ORIGINAL_CLASSES],
    **base.SCENARIOS,
}

MODELS = [
    "CatBoost",
    "RandomForest",
    "ExtraTrees",
    "HistGB",
    "SVM",
    "MLP",
    "CNN",
    "RNN",
]

GRID = {
    "context": [False, True],
    "weights": ["None", "SqrtBalanced", "Balanced"],
    "profile": [0, 1],
}

# core.py с реализацией CNN и RNN
CORE_DIR = Path(__file__).resolve().parent


def make_features(dev, use_depth_context):
    curves = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE"]

    percentiles = (
        dev.groupby("Well Name")[curves]
        .rank(pct=True)
        .add_suffix("_percentile")
    )

    X = dev[FEATURES].join(percentiles)

    if use_depth_context:
        keys = ["Well Name", "Depth"]
        grid = dev.groupby(keys, as_index=False, sort=True)[curves].mean()

        depth_step = grid.groupby("Well Name")["Depth"].diff()
        segments = (depth_step.isna() | depth_step.gt(0.51)).cumsum()
        by_segment = grid.groupby(segments)

        previous = by_segment[curves].shift(1)
        following = by_segment[curves].shift(-1)

        width = by_segment["Depth"].shift(-1) - by_segment["Depth"].shift(1)
        gradient = (following - previous).div(width, axis=0)

        context = pd.concat(
            [
                grid[keys],
                previous.add_suffix("_prev"),
                following.add_suffix("_next"),
                gradient.add_suffix("_gradient"),
            ],
            axis=1,
        ).set_index(keys)

        matched = dev[keys].join(context, on=keys, validate="many_to_one")
        X = X.join(matched.drop(columns=keys))

    return X.to_numpy(dtype=float)


def make_sequence(X, use_depth_context):
    """Три позиции для CNN и RNN: выше, текущая глубина, ниже."""
    current = X[:, :5]
    extra = X[:, 5:]

    if use_depth_context:
        previous = X[:, -15:-10]
        following = X[:, -10:-5]

        # Дополнительные признаки текущей глубины и пять градиентов.
        extra = np.column_stack([X[:, 5:-15], X[:, -5:]])
    else:
        # Сохраняем форму входа сети, повторяя текущий отсчёт.
        previous = current
        following = current

    return np.stack(
        [
            np.column_stack([previous, extra]),
            np.column_stack([current, extra]),
            np.column_stack([following, extra]),
        ],
        axis=1,
    )


def make_model(name, profile, weights):
    if name == "CatBoost":
        return base.make_model().set_params(
            depth=[4, 6][profile],
            auto_class_weights=weights,
        )

    if name in ("RandomForest", "ExtraTrees"):
        classifier = (
            RandomForestClassifier
            if name == "RandomForest"
            else ExtraTreesClassifier
        )
        return classifier(
            n_estimators=150,
            min_samples_leaf=[2, 5][profile],
            random_state=42,
        )

    if name == "HistGB":
        return HistGradientBoostingClassifier(
            max_leaf_nodes=[11, 23][profile],
            early_stopping=False,
            random_state=42,
        )

    if name == "SVM":
        return SVC(
            C=[1, 8][profile],
            probability=True,
            random_state=42,
        )

    if name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=[(32,), (64, 32)][profile],
            max_iter=200,
            random_state=42,
        )

    if name in ("CNN", "RNN"):
        from core import SequenceNet

        power = {"None": 0, "SqrtBalanced": 0.5, "Balanced": 1}[weights]
        return SequenceNet(
            kind=name,
            width=[12, 24][profile],
            rate=0.003,
            epochs=40,
            weight=power,
        )

    raise ValueError(f"Неизвестная модель: {name}")


def fit_predict(name, config, X_train, y_train, X_val):
    """Обучить модель и вернуть вероятности в порядке номеров классов."""
    model = make_model(name, config["profile"], config["weights"])
    classes = np.unique(y_train)

    # Для класса, отсутствующего в обучении, вероятность равна нулю.
    probabilities = np.zeros((len(X_val), 9))

    if len(classes) == 1:
        probabilities[:, classes[0] - 1] = 1.0
        return probabilities

    # На краях непрерывных участков часть глубинных признаков пуста.
    if name != "CatBoost":
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        X_train = imputer.fit_transform(X_train)
        X_val = imputer.transform(X_val)

    if name in ("CNN", "RNN"):
        train_sequence = make_sequence(X_train, config["context"])
        val_sequence = make_sequence(X_val, config["context"])

        model.fit(train_sequence, y_train)

        # SequenceNet имеет девять выходов. Берём выходы обученных классов.
        logits, _ = model.forward((val_sequence - model.mu) / model.sd)
        probabilities[:, classes - 1] = softmax(
            logits[:, classes - 1], axis=1
        )

    else:
        if name in ("SVM", "MLP"):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)

        if name == "CatBoost":
            model.fit(X_train, y_train)
        else:
            # Частоты пересчитываются при каждом fit по его обучающим строкам.
            counts = np.bincount(y_train)
            power = {
                "None": 0,
                "SqrtBalanced": 0.5,
                "Balanced": 1,
            }[config["weights"]]

            sample_weight = (counts.max() / counts[y_train]) ** power
            sample_weight /= sample_weight.mean()

            model.fit(X_train, y_train, sample_weight=sample_weight)

        columns = model.classes_.astype(int) - 1
        probabilities[:, columns] = model.predict_proba(X_val)

    if (
        not np.isfinite(probabilities).all()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError(f"Некорректные вероятности: {name}, {config}")

    return probabilities


def run(data_path, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    core_source = None
    if {"CNN", "RNN"}.intersection(MODELS):
        core_source = (CORE_DIR / "core.py").read_bytes()

    df = pd.read_csv(data_path)
    dev = df.loc[df["Well Name"] != "Recruit F9"].copy()
    dev["Source_Row_ID"] = dev.index
    dev = dev.reset_index(drop=True)

    wells = dev["Well Name"].to_numpy()

    if dev[["Well Name", "Depth"]].isna().any().any():
        raise ValueError("Проверь пропуски в Well Name и Depth.")
    if len(np.unique(wells)) < 3:
        raise ValueError("Для вложенной проверки нужны хотя бы три скважины.")
    if not dev["Facies"].isin(base.ORIGINAL_CLASSES).all():
        raise ValueError("Обнаружена неизвестная фация.")

    y_original = dev["Facies"].to_numpy(dtype=int)
    X = {
        mode: make_features(dev, mode)
        for mode in GRID["context"]
    }
    folds = list(LeaveOneGroupOut().split(dev, groups=wells))

    cache = out_dir / "cache"
    cache.mkdir(exist_ok=True)

    # При изменении исходных данных или кода используется новый набор прогнозов.
    version = joblib.hash((
        Path(__file__).read_bytes(),
        Path(base.__file__).read_bytes(),
        data_path.read_bytes(),
        core_source,
    ))

    summary, by_well, trials = [], [], []

    for name in MODELS:
        for scenario, facies_groups in SCENARIOS.items():
            print(f"\n{name} | {scenario}", flush=True)

            group_ids = np.arange(1, len(facies_groups) + 1)
            group_names = np.array([
                "+".join(map(str, members))
                for members in facies_groups
            ])
            facies_to_group = {
                facies: group_id
                for group_id, members in enumerate(facies_groups, start=1)
                for facies in members
            }
            y_grouped = dev["Facies"].map(facies_to_group).to_numpy(dtype=int)

            methods = ["direct"]
            if scenario != "original_9":
                methods.append("summed")

            oof = np.full((len(dev), len(group_ids)), np.nan)
            well_scores = []

            def evaluate(train_idx, val_idx, method, config):
                features = X[config["context"]]

                if method == "summed":
                    target = y_original
                    task = "original_9"
                else:
                    target = y_grouped
                    task = scenario

                key = joblib.hash((
                    version, name, task, config, train_idx, val_idx
                ))
                path = cache / f"{key}.npy"

                if path.exists():
                    probabilities = np.load(path)
                else:
                    probabilities = fit_predict(
                        name,
                        config,
                        features[train_idx],
                        target[train_idx],
                        features[val_idx],
                    )
                    temporary = path.with_suffix(".tmp.npy")
                    np.save(temporary, probabilities)
                    temporary.replace(path)

                if method == "direct":
                    return probabilities[:, :len(group_ids)]

                return np.column_stack([
                    probabilities[:, np.array(members) - 1].sum(axis=1)
                    for members in facies_groups
                ])

            for train_idx, val_idx in folds:
                well = wells[val_idx[0]]
                info = {"model": name, "scenario": scenario, "well": well}

                inner_folds = list(
                    LeaveOneGroupOut().split(
                        train_idx, groups=wells[train_idx]
                    )
                )
                best_score = -1.0

                # Внутренний цикл выбирает настройки на обучающих скважинах.
                for method in methods:
                    for config in ParameterGrid(GRID):
                        scores = []

                        for fit_idx, check_idx in inner_folds:
                            fit = train_idx[fit_idx]
                            check = train_idx[check_idx]

                            # Одно обучение подходит для обоих порядков пары
                            # исключённых скважин. В подборе участвует только check.
                            pair = np.union1d(check, val_idx)
                            probabilities = evaluate(fit, pair, method, config)
                            positions = np.searchsorted(pair, check)
                            prediction = probabilities[positions].argmax(axis=1) + 1

                            truth = y_grouped[check]
                            result = base.metrics(
                                truth, prediction, np.unique(truth)
                            )
                            scores.append(result["macro_f1"])

                        score = float(np.mean(scores))
                        trials.append({
                            **info,
                            "method": method,
                            **config,
                            "inner_f1": score,
                        })

                        if score > best_score:
                            best_score = score
                            best_method = method
                            best_config = config

                # Внешний цикл оценивает выбранную конфигурацию.
                probabilities = evaluate(
                    train_idx, val_idx, best_method, best_config
                )
                oof[val_idx] = probabilities

                truth = y_grouped[val_idx]
                prediction = probabilities.argmax(axis=1) + 1
                result = base.metrics(truth, prediction, np.unique(truth))

                well_scores.append(result["macro_f1"])
                by_well.append({
                    **info,
                    "method": best_method,
                    **best_config,
                    **result,
                })

                print(
                    f"  {well} | Macro-F1 = {result['macro_f1']:.4f} "
                    f"| {best_method} | {best_config}",
                    flush=True,
                )

            if not np.isfinite(oof).all():
                raise RuntimeError(f"Есть строки без прогноза: {name}, {scenario}")

            prediction = oof.argmax(axis=1) + 1
            overall = base.metrics(y_grouped, prediction, group_ids)

            summary.append({
                "model": name,
                "scenario": scenario,
                "mean_well_f1": np.mean(well_scores),
                "min_well_f1": min(well_scores),
                "pooled_f1": overall["macro_f1"],
                "accuracy": overall["accuracy"],
            })

            results = dev[
                ["Source_Row_ID", "Well Name", "Depth", "Facies"]
            ].copy()
            results["True_Group"] = group_names[y_grouped - 1]
            results["Prediction"] = group_names[prediction - 1]
            results[[f"P_{group}" for group in group_names]] = oof

            results.to_csv(
                out_dir / f"oof_{name}_{scenario}.csv",
                index=False,
            )

    ranking = pd.DataFrame(summary).sort_values(
        ["scenario", "mean_well_f1", "min_well_f1", "pooled_f1"],
        ascending=[True, False, False, False],
    )
    top3 = ranking.groupby("scenario").head(3)

    ranking.to_csv(out_dir / "ranking.csv", index=False)
    top3.to_csv(out_dir / "top3.csv", index=False)
    pd.DataFrame(by_well).to_csv(out_dir / "metrics_by_well.csv", index=False)
    pd.DataFrame(trials).to_csv(out_dir / "search.csv", index=False)

    print("\nТоп-3 классификаторов по каждой схеме фаций")
    print(top3.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(
            ROOT / "data" / "facies_data.csv",
            ROOT / "results" / "classifier_search",
        )