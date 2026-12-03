from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut


ROOT = Path(__file__).resolve().parents[2]

SCENARIOS = {
    "merge_5_6_and_8_9": [(1,), (2,), (3,), (4,), (5, 6), (7,), (8, 9)],
    "merge_2_3_and_8_9": [(1,), (2, 3), (4,), (5,), (6,), (7,), (8, 9)],
    "merge_2_3_5_6_8_9": [(1,), (2, 3), (4,), (5, 6), (7,), (8, 9)],
}
SCENARIO = "merge_2_3_5_6_8_9"

FEATURES = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE", "RELPOS", "NM_M"]
ORIGINAL_CLASSES = list(range(1, 10))
AUTO_CLASS_WEIGHTS = "SqrtBalanced"
USE_DEPTH_CONTEXT = False

def make_model():
    return CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.05,
        loss_function="MultiClass",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
        auto_class_weights=AUTO_CLASS_WEIGHTS,
    )


def metrics(y_true, y_pred, labels):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
    }


def plot_curves(dev, members, out_dir):
    a, b = members
    subset = dev.loc[dev["Facies"].isin(members)]
    wells = [
        well for well, rows in subset.groupby("Well Name")
        if rows["Facies"].nunique() == 2
    ]
    if not wells:
        return

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, layout="constrained"
    )
    positions = np.arange(len(wells))

    for ax, curve in zip(axes, ["GR", "PE"]):
        for facies, offset, color in [(a, -0.18, "#487995"), (b, 0.18, "#be7941")]:
            samples = [
                subset.loc[
                    subset["Well Name"].eq(well) & subset["Facies"].eq(facies),
                    curve,
                ].to_numpy()
                for well in wells
            ]
            ax.boxplot(
                samples,
                positions=positions + offset,
                widths=0.28,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.6},
                medianprops={"color": "#202020"},
            )
            ax.plot([], [], color=color, linewidth=8, label=f"Фация {facies}")

        ax.set_ylabel(curve)
        ax.grid(axis="y", alpha=0.2)

    axes[0].legend()
    axes[-1].set_xticks(positions, wells, rotation=20, ha="right")
    fig.suptitle(f"Каротаж по скважинам · исходные фации {a} и {b}")
    fig.savefig(out_dir / f"logs_{a}_{b}.png", dpi=170)
    plt.close(fig)


def run(data_path, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    facies_groups = SCENARIOS[SCENARIO]
    group_ids = list(range(1, len(facies_groups) + 1))

    group_names = {
        group_id: "+".join(map(str, members))
        for group_id, members in enumerate(facies_groups, start=1)
    }
    facies_to_group = {
        facies: group_id
        for group_id, members in enumerate(facies_groups, start=1)
        for facies in members
    }

    df = pd.read_csv(data_path)
    dev = df.loc[df["Well Name"] != "Recruit F9"].copy()

    curves = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE"]
    percentiles = (
        dev.groupby("Well Name")[curves]
        .rank(pct=True)
        .add_suffix("_percentile")
    )

    X = dev[FEATURES].join(percentiles)
    if USE_DEPTH_CONTEXT:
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
    y_original = dev["Facies"]
    y_grouped = y_original.map(facies_to_group)
    wells = dev["Well Name"]

    if y_grouped.isna().any():
        raise ValueError("Есть исходная фация, которой нет в схеме объединения")
    y_grouped = y_grouped.astype(int)

    print(f"Скважин: {wells.nunique()}, строк: {len(dev)}, групп: {len(group_ids)}")
    print("Группы:", ", ".join(group_names.values()))

    oof_summed = np.full(len(dev), -1, dtype=int)
    oof_direct = np.full(len(dev), -1, dtype=int)

    for train_idx, val_idx in LeaveOneGroupOut().split(X, groups=wells):
        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        # Вариант 1. Обучаемся на исходных фациях, затем складываем вероятности.
        model_original = make_model()
        model_original.fit(X_train, y_original.iloc[train_idx])

        probabilities = pd.DataFrame(
            model_original.predict_proba(X_val),
            columns=model_original.classes_,
        ).reindex(columns=ORIGINAL_CLASSES, fill_value=0.0)

        group_probabilities = pd.DataFrame({
            group_id: probabilities[list(members)].sum(axis=1)
            for group_id, members in enumerate(facies_groups, start=1)
        })

        oof_summed[val_idx] = group_probabilities.idxmax(axis=1).to_numpy(dtype=int)

        # Вариант 2. Сразу обучаемся предсказывать объединённые группы.
        model_grouped = make_model()
        model_grouped.fit(X_train, y_grouped.iloc[train_idx])
        oof_direct[val_idx] = np.asarray(model_grouped.predict(X_val)).ravel().astype(int)

    if (oof_summed == -1).any() or (oof_direct == -1).any():
        raise RuntimeError("Часть строк осталась без прогноза")

    results = dev[["Well Name", "Depth", "Facies"]].copy()
    results["True_Group"] = y_grouped.map(group_names)
    results["Prediction_Summed"] = pd.Series(
        oof_summed, index=dev.index
    ).map(group_names)
    results["Prediction_Direct"] = pd.Series(
        oof_direct, index=dev.index
    ).map(group_names)
    results.to_csv(out_dir / "oof_predictions.csv", index=False)

    summary, by_well = [], []

    for name, title, prediction in [
        ("summed", "Сложение вероятностей", oof_summed),
        ("direct", "Прямое обучение на группах", oof_direct),
    ]:
        summary.append({"method": name, **metrics(y_grouped, prediction, group_ids)})

        for well in wells.unique():
            mask = wells.eq(well).to_numpy()
            y_well = y_grouped.iloc[mask]
            by_well.append({
                "method": name,
                "well": well,
                **metrics(y_well, prediction[mask], sorted(y_well.unique())),
            })

        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        matrix = ConfusionMatrixDisplay.from_predictions(
            y_grouped,
            prediction,
            labels=group_ids,
            display_labels=list(group_names.values()),
            normalize="true",
            values_format=".2f",
            cmap="Greens",
            ax=ax,
        )
        matrix.im_.set_clim(0, 1)
        ax.set(title=title, xlabel="Прогноз", ylabel="Истинная группа")
        fig.savefig(out_dir / f"confusion_{name}.png", dpi=170)
        plt.close(fig)

    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(by_well).to_csv(out_dir / "metrics_by_well.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    for members in facies_groups:
        if len(members) == 2:
            plot_curves(dev, members, out_dir)


if __name__ == "__main__":
    run(
        ROOT / "data" / "facies_data.csv",
        ROOT / "results" / f"{SCENARIO}_norm_{AUTO_CLASS_WEIGHTS}_depth_{USE_DEPTH_CONTEXT}",
    )