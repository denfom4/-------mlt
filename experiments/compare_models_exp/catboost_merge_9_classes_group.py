from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from matplotlib.colors import BoundaryNorm
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "facies_data.csv"
RESULTS_DIR = ROOT / "results" / "9_classes_grouped"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

features = [
    "GR", "ILD_log10", "DeltaPHI", "PHIND",
    "PE", "RELPOS", "NM_M",
]

df = pd.read_csv(DATA_PATH)
dev = df.loc[df["Well Name"] != "Recruit F9"].copy()

X = dev[features]
y_train_labels = dev["Facies"]
y_grouped = y_train_labels.replace({9: 8})
groups = dev["Well Name"]

original_classes = sorted(y_train_labels.unique())
classes = sorted(y_grouped.unique())
class_labels = ["8+9" if facies == 8 else str(facies) for facies in classes]

print(f"Скважин: {groups.nunique()}, строк: {len(dev)}")
print("Классы для обучения:", original_classes)
print("Группы для оценки:", class_labels)

cv = LeaveOneGroupOut()
oof_pred = np.full(len(dev), -1, dtype=int)
oof_conf = np.full(len(dev), np.nan)

for train_idx, val_idx in cv.split(X, y_train_labels, groups):
    model = CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.05,
        loss_function="MultiClass",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )

    model.fit(X.iloc[train_idx], y_train_labels.iloc[train_idx])

    probabilities = pd.DataFrame(
        model.predict_proba(X.iloc[val_idx]),
        columns=model.classes_,
    )

    # Для класса, отсутствующего в обучающем разбиении, вероятность равна нулю.
    probabilities = probabilities.reindex(
        columns=original_classes,
        fill_value=0.0,
    )

    # Код 8 теперь обозначает группу 8+9.
    probabilities[8] = probabilities[8] + probabilities[9]
    probabilities = probabilities.drop(columns=9)

    oof_pred[val_idx] = probabilities.idxmax(axis=1).to_numpy(dtype=int)
    oof_conf[val_idx] = probabilities.max(axis=1).to_numpy()

if (oof_pred == -1).any():
    raise RuntimeError("Часть строк осталась без прогноза")

accuracy = accuracy_score(y_grouped, oof_pred)
macro_f1 = f1_score(
    y_grouped,
    oof_pred,
    labels=classes,
    average="macro",
    zero_division=0,
)

print(f"OOF Accuracy: {accuracy:.4f}")
print(f"OOF Macro-F1: {macro_f1:.4f}")

pd.DataFrame([{
    "model": "CatBoost_9_classes_grouped",
    "wells": groups.nunique(),
    "intervals": len(dev),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
}]).to_csv(RESULTS_DIR / "metrics.csv", index=False)

results = dev[["Well Name", "Depth", "GR", "Facies"]].copy()
results["Facies_Group"] = y_grouped
results["Prediction"] = oof_pred
results["Confidence"] = oof_conf
results["Error"] = (results["Facies_Group"] != results["Prediction"]).astype(int)
results = results.sort_values(["Well Name", "Depth"], kind="stable")
results.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)

# Матрица ошибок по восьми группам.
fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
ConfusionMatrixDisplay.from_predictions(
    y_grouped,
    oof_pred,
    labels=classes,
    display_labels=class_labels,
    normalize="true",
    values_format=".2f",
    cmap="Greens",
    ax=ax,
)
ax.set(
    title="CatBoost · сложение вероятностей фаций 8 и 9",
    xlabel="Предсказанная группа",
    ylabel="Истинная группа",
)
fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=170)
plt.close(fig)

# Исходная Facies позволяет проверить фации 8 и 9 по отдельности.
original_8_9 = results.loc[results["Facies"].isin([8, 9])]
breakdown = pd.crosstab(
    original_8_9["Facies"],
    original_8_9["Prediction"],
).reindex(index=[8, 9], columns=classes, fill_value=0)
breakdown.columns = class_labels

print("\nКуда попали исходные фации 8 и 9:")
print(breakdown)
breakdown.to_csv(RESULTS_DIR / "original_8_9_breakdown.csv")


def plot_well(well_name):
    well = results.loc[results["Well Name"] == well_name]
    depth = well["Depth"].to_numpy()

    edges = np.empty(len(depth) + 1)
    edges[1:-1] = (depth[:-1] + depth[1:]) / 2
    edges[0] = depth[0] - (depth[1] - depth[0]) / 2
    edges[-1] = depth[-1] + (depth[-1] - depth[-2]) / 2

    cmap = plt.get_cmap("tab10", len(classes))
    boundaries = np.arange(0.5, len(classes) + 1.5)
    norm = BoundaryNorm(boundaries, cmap.N)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(7, 9),
        sharey=True,
        layout="constrained",
        gridspec_kw={"width_ratios": [2, 1, 1]},
    )

    axes[0].plot(well["GR"], depth, color="#166534")
    axes[0].set(xlabel="GR", ylabel="Глубина")
    axes[0].invert_yaxis()

    for ax, column, title in zip(
        axes[1:],
        ["Facies_Group", "Prediction"],
        ["Истинная группа", "Прогноз"],
    ):
        image = ax.pcolormesh(
            [0, 1],
            edges,
            well[column].to_numpy().reshape(-1, 1),
            cmap=cmap,
            norm=norm,
            shading="flat",
        )
        ax.set(title=title, xticks=[])

    colorbar = fig.colorbar(image, ax=axes[1:], ticks=classes)
    colorbar.set_ticklabels(class_labels)

    well_accuracy = accuracy_score(well["Facies_Group"], well["Prediction"])
    fig.suptitle(f"{well_name} · accuracy {well_accuracy:.1%}")
    fig.savefig(RESULTS_DIR / f"{well_name}.png", dpi=170)
    plt.close(fig)


plot_well("NEWBY")
plot_well("SHRIMPLIN")