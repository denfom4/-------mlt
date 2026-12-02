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
RESULTS_DIR = ROOT / "results" / "merge_8_9_with_recruit"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

features = [
    "GR", "ILD_log10", "DeltaPHI", "PHIND",
    "PE", "RELPOS", "NM_M",
]

df = pd.read_csv(DATA_PATH)

# Оставляем семь реальных скважин.
dev = df.loc[df["Well Name"] != "Recruit F9"].copy()

# Исходная Facies остаётся для последующего разбора.
dev["Facies_Group"] = dev["Facies"].replace({9: 8})

X = dev[features]
y = dev["Facies_Group"]
groups = dev["Well Name"]

classes = sorted(y.unique())
class_labels = ["8+9" if facies == 8 else str(facies) for facies in classes]

print(f"Скважин: {groups.nunique()}, строк: {len(dev)}")
print("Классы модели:", class_labels)
#тут отдельно добавляю псевдоскважину
recruit = df.loc[df["Well Name"] == "Recruit F9"]
X_recruit = recruit[features]
y_recruit = recruit["Facies"].replace({9: 8})
# В каждом прогоне обучаемся на шести скважинах и проверяем на седьмой.
cv = LeaveOneGroupOut()
oof_pred = np.full(len(dev), -1, dtype=int)
oof_conf = np.full(len(dev), np.nan)

for train_idx, val_idx in cv.split(X, y, groups):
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

    X_train = pd.concat([X.iloc[train_idx], X_recruit], ignore_index=True)
    y_train = pd.concat([y.iloc[train_idx], y_recruit], ignore_index=True)

    model.fit(X_train, y_train)

    X_val = X.iloc[val_idx]
    oof_pred[val_idx] = np.asarray(model.predict(X_val)).ravel().astype(int)
    oof_conf[val_idx] = model.predict_proba(X_val).max(axis=1)

assert np.all(oof_pred != -1), "Часть строк осталась без прогноза"

print(f"OOF Accuracy: {accuracy_score(y, oof_pred):.4f}")
print(
    f"OOF Macro-F1: "
    f"{f1_score(y, oof_pred, labels=classes, average='macro', zero_division=0):.4f}"
)

# В CSV попадают и исходная фация, и укрупнённая метка.
results = dev[["Well Name", "Depth", "GR", "Facies", "Facies_Group"]].copy()
results["Prediction"] = oof_pred
results["Confidence"] = oof_conf
results["Error"] = (results["Facies_Group"] != results["Prediction"]).astype(int)

results = results.sort_values(["Well Name", "Depth"], kind="stable")
results.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)

# Матрица ошибок по восьми группам.
fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
ConfusionMatrixDisplay.from_predictions(
    y,
    oof_pred,
    labels=classes,
    display_labels=class_labels,
    normalize="true",
    values_format=".2f",
    cmap="Greens",
    ax=ax,
)
ax.set(
    title="CatBoost · фации 8 и 9 объединены",
    xlabel="Предсказанная группа",
    ylabel="Истинная группа",
)
fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=170)
plt.close(fig)

# Отдельно проверяем обе исходные фации внутри объединённого класса.
original_8_9 = results.loc[results["Facies"].isin([8, 9])]
breakdown = pd.crosstab(
    original_8_9["Facies"],
    original_8_9["Prediction"],
).reindex(index=[8, 9], columns=classes, fill_value=0)

print("\nКуда попали исходные фации 8 и 9:")
print(breakdown)
breakdown.to_csv(RESULTS_DIR / "original_8_9_breakdown.csv")


def plot_well(well_name):
    well = results.loc[results["Well Name"] == well_name]
    depth = well["Depth"].to_numpy()

    # Границы интервалов между соседними точками каротажа.
    edges = np.empty(len(depth) + 1)
    edges[1:-1] = (depth[:-1] + depth[1:]) / 2
    edges[0] = depth[0] - (depth[1] - depth[0]) / 2
    edges[-1] = depth[-1] + (depth[-1] - depth[-2]) / 2

    cmap = plt.get_cmap("tab10", len(classes))
    boundaries = np.arange(0.5, len(classes) + 1.5)
    norm = BoundaryNorm(boundaries, cmap.N)

    fig, axes = plt.subplots(
        1, 3, figsize=(7, 9), sharey=True, layout="constrained",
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