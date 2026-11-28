"""Generate readable summary plots for ensemble, bagging, and boosting reports."""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "evaluation" / "figures"
ENSEMBLE_BAG_BOOST = FIGURES / "ensemble-bag-boost"
ALL_MODELS = FIGURES / "all"
TEST_NOTE = (
    "Validation is used for selection. The test split has been inspected previously; "
    "test results are descriptive, not a fresh confirmation."
)
PALETTE = {
    "normal": "#64748b",
    "ensemble": "#2878b5",
    "bagging": "#2a9d72",
    "boosting": "#8b5cf6",
    "uniform": "#2878b5",
    "inverse_brier": "#2a9d72",
    "optimized_brier": "#e08b2c",
    "normal_source": "#64748b",
    "adaboost": "#d97706",
    "logit_gradient": "#7c3aed",
    "xgboost": "#2563eb",
    "lightgbm": "#16a085",
}
SHORT_NAMES = {
    "graphsage": "SAGE",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "logit_gradient": "Logit-grad",
}
SCHEME_SHORT = {
    "uniform": "uni",
    "inverse_brier": "inv",
    "optimized_brier": "opt",
}


def load_report(filename):
    with (FIGURES / filename).open(encoding="utf-8") as file:
        return json.load(file)


def short_name(name):
    return SHORT_NAMES.get(name.lower(), name.upper())


def row_label(models, sources=None):
    if sources:
        components = []
        source_labels = {
            "normal": "N",
            "ensemble": "Ens",
            "bagging": "Bag",
            "adaboost": "Ada",
            "logit_gradient": "Logit",
            "xgboost": "XGB",
            "lightgbm": "LGBM",
        }
        for source, model in zip(sources, models):
            component = model.lower()
            prefix = f"{source}:"
            if component.startswith(prefix):
                component = component[len(prefix):]
            component = component.replace("graphsage", "SAGE")
            component = component.replace("inverse_brier", "inv")
            component = component.replace("optimized_brier", "opt")
            component = component.replace("logit_gradient", "logit-grad")
            if source in {"xgboost", "lightgbm"} and component == source:
                components.append(short_name(source))
            else:
                components.append(f"{source_labels.get(source, source)}:{component}")
    else:
        components = [short_name(model) for model in models]
    return " + ".join(components)


def result_row(entry, kind):
    models = entry["models"]
    sources = entry.get("sources")
    val = entry["validation"]["metrics_at_0_5"]
    test = entry["test"]["metrics_at_0_5"]
    return {
        "kind": kind,
        "models": models,
        "sources": sources,
        "label": row_label(models, sources),
        "model_count": len(models),
        "scheme": entry["weight_scheme"],
        "validation": val,
        "test": test,
        "val_brier": entry["validation"]["brier_score"],
        "test_brier": entry["test"]["brier_score"],
        "val_safety": entry["validation"]["metrics_at_safety_threshold"],
        "test_safety": entry["test"]["metrics_at_validation_safety_threshold"],
        "threshold": entry["validation"]["threshold"],
    }


def normal_rows(report):
    rows = []
    for model, entry in report["base_models"].items():
        rows.append(
            {
                "kind": "normal",
                "models": [model],
                "sources": None,
                "label": short_name(model),
                "model_count": 1,
                "scheme": "normal",
                "validation": entry["validation"],
                "test": entry["test"],
                "val_brier": entry["validation_brier_score"],
                "test_brier": entry["test_brier_score"],
                "val_safety": None,
                "test_safety": None,
                "threshold": 0.5,
            }
        )
    return rows


def ranking_key(row):
    return (
        row["validation"]["dangerous_error_rate"],
        -row["validation"]["f1"],
        row["val_brier"],
    )


def ranked(rows):
    return sorted(rows, key=ranking_key)


def format_combo(row):
    prefix = {"normal": "Normal", "ensemble": "Ensemble", "bagging": "Bagging", "boosting": "Boosting"}[
        row["kind"]
    ]
    scheme = f" [{SCHEME_SHORT[row['scheme']]}]" if row["scheme"] in SCHEME_SHORT else ""
    return f"{prefix}: {row['label']}{scheme}"


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1e293b",
            "text.color": "#0f172a",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
        }
    )


def save(fig, folder, filename, note=TEST_NOTE):
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.015, 0.055, 0.99, 0.96))
    fig.text(0.015, 0.015, note, ha="left", va="bottom", fontsize=7.5, color="#475569")
    fig.savefig(folder / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def heatmap(rows, metric_key, title, filename, value_format, cmap, vmin=None, vmax=None):
    schemes = ["uniform", "inverse_brier", "optimized_brier"]
    labels = sorted({row["label"] for row in rows}, key=lambda label: (label.count("+"), label))
    lookup = {(row["label"], row["scheme"]): row for row in rows}
    matrix = np.array(
        [
            [
                lookup[(label, scheme)]["validation"][metric_key]
                if metric_key in lookup[(label, scheme)]["validation"]
                else lookup[(label, scheme)]["val_brier"]
                for scheme in schemes
            ]
            for label in labels
        ]
    )
    if vmax is None:
        vmax = float(np.nanmax(matrix))
    if vmin is None:
        vmin = float(np.nanmin(matrix))
    fig, ax = plt.subplots(figsize=(11, max(8, len(labels) * 0.31)))
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(schemes)), [s.replace("_", " ").title() for s in schemes])
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax.set_title(title)
    ax.set_xlabel("Weighting scheme")
    ax.set_ylabel("Model subset")
    ax.grid(False)
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            value = matrix[y, x]
            text = f"{value:.2%}" if value_format == "percent" else value_format.format(value)
            ax.text(x, y, text, ha="center", va="center", fontsize=7, color="#111827")
    fig.colorbar(image, ax=ax, label="Rate" if value_format == "percent" else "Score", shrink=0.8)
    save(fig, ENSEMBLE_BAG_BOOST, filename)


def paired_rate_plot(rows, title, filename, value_getter, top_n=15):
    selected = ranked(rows)[:top_n]
    selected.reverse()
    fig, ax = plt.subplots(figsize=(12, max(6.5, len(selected) * 0.39)))
    y = np.arange(len(selected))
    for i, row in enumerate(selected):
        val = value_getter(row, "validation")
        test = value_getter(row, "test")
        ax.plot([val * 100, test * 100], [i, i], color="#94a3b8", lw=1.2, zorder=1)
        ax.scatter(val * 100, i, color=PALETTE[row["kind"]], s=38, label="Validation @ 0.5" if i == 0 else None, zorder=3)
        ax.scatter(test * 100, i, color="#e76f51", marker="D", s=32, label="Test @ 0.5" if i == 0 else None, zorder=3)
    ax.set_yticks(y, [row["label"] for row in selected], fontsize=8)
    ax.set_xlabel("Dangerous-error rate (%)")
    ax.set_ylabel("Configuration (ordered by validation safety)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(axis="x")
    save(fig, ENSEMBLE_BAG_BOOST, filename)


def scatter_validation_test(rows, title, filename):
    fig, ax = plt.subplots(figsize=(9, 7))
    schemes = ["uniform", "inverse_brier", "optimized_brier"]
    for scheme in schemes:
        chosen = [row for row in rows if row["scheme"] == scheme]
        ax.scatter(
            [row["validation"]["dangerous_error_rate"] * 100 for row in chosen],
            [row["test"]["dangerous_error_rate"] * 100 for row in chosen],
            color=PALETTE[scheme],
            alpha=0.72,
            s=34,
            label=scheme.replace("_", " ").title(),
            edgecolors="white",
            linewidths=0.35,
        )
    limit = max(
        max(row["validation"]["dangerous_error_rate"] for row in rows),
        max(row["test"]["dangerous_error_rate"] for row in rows),
    ) * 100 * 1.08
    ax.plot([0, limit], [0, limit], color="#64748b", ls=":", label="Equal validation/test")
    ax.axvline(2, color="#dc2626", ls="--", lw=1, label="2% reference")
    ax.axhline(2, color="#dc2626", ls="--", lw=1)
    ax.set_xlim(left=0, right=limit)
    ax.set_ylim(bottom=0, top=limit)
    ax.set_xlabel("Validation dangerous-error rate @ 0.5 (%)")
    ax.set_ylabel("Test dangerous-error rate @ 0.5 (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, filename)


def confusion_matrix_plot(rows, kind):
    row = ranked([item for item in rows if item["model_count"] > 1])[0]
    metrics = row["test"]
    matrix = np.array(
        [
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    for y in range(2):
        for x in range(2):
            value = int(matrix[y, x])
            color = "white" if value > matrix.max() * 0.55 else "#0f172a"
            ax.text(x, y, f"{value:,}", ha="center", va="center", fontsize=16, fontweight="bold", color=color)
    ax.set_xticks([0, 1], ["Feasible", "Infeasible"])
    ax.set_yticks([0, 1], ["Feasible", "Infeasible"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{kind.title()} champion confusion matrix (test @ 0.5)\n{row['label']}")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Trade count", shrink=0.82)
    save(fig, ENSEMBLE_BAG_BOOST, f"{kind}_09_test_confusion_matrix.png")


def plot_ensemble(ensemble):
    rows = [result_row(entry, "ensemble") for entry in ensemble["results"]]
    heatmap(
        rows,
        "dangerous_error_rate",
        "Ensemble configurations: validation dangerous-error rate",
        "ensemble_01_validation_danger_heatmap.png",
        "percent",
        "YlOrRd",
        0,
    )
    # Reuse the same result grid but draw test rates through a temporary metric field.
    for row in rows:
        row["validation"]["test_danger_for_plot"] = row["test"]["dangerous_error_rate"]
    heatmap(
        rows,
        "test_danger_for_plot",
        "Ensemble configurations: held-out test dangerous-error rate",
        "ensemble_02_test_danger_heatmap.png",
        "percent",
        "YlOrRd",
        0,
    )
    heatmap(
        rows,
        "f1",
        "Ensemble configurations: validation F1 at 0.5",
        "ensemble_03_validation_f1_heatmap.png",
        "{:.3f}",
        "YlGn",
        0.9,
        1,
    )
    paired_rate_plot(
        rows,
        "Top 15 ensemble configurations: validation vs test safety",
        "ensemble_04_top15_danger_validation_test.png",
        lambda row, split: row[split]["dangerous_error_rate"],
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    schemes = ["uniform", "inverse_brier", "optimized_brier"]
    data = [[row["val_brier"] for row in rows if row["scheme"] == scheme] for scheme in schemes]
    bp = ax.boxplot(data, tick_labels=[s.replace("_", " ").title() for s in schemes], patch_artist=True, showmeans=True)
    for box, scheme in zip(bp["boxes"], schemes):
        box.set_facecolor(PALETTE[scheme])
        box.set_alpha(0.72)
    ax.set_title("Ensemble validation Brier score by weighting scheme")
    ax.set_ylabel("Validation Brier score (lower is better)")
    ax.set_xlabel("Weighting scheme")
    save(fig, ENSEMBLE_BAG_BOOST, "ensemble_05_validation_brier_by_weight_scheme.png", note="Validation-only comparison.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    offsets = {"uniform": -0.13, "inverse_brier": 0, "optimized_brier": 0.13}
    for ax, scheme in zip(axes, schemes):
        chosen = [row for row in rows if row["scheme"] == scheme]
        for count in range(1, 6):
            group = [row for row in chosen if row["model_count"] == count]
            ax.scatter(
                [count + offsets[scheme]] * len(group),
                [r["validation"]["dangerous_error_rate"] * 100 for r in group],
                color=PALETTE[scheme],
                alpha=0.65,
                s=30,
            )
        ax.set_title(scheme.replace("_", " ").title())
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Number of base models")
        ax.grid(axis="y")
    axes[0].set_ylabel("Validation dangerous-error rate @ 0.5 (%)")
    fig.suptitle("Ensemble size and validation safety", fontweight="bold")
    save(fig, ENSEMBLE_BAG_BOOST, "ensemble_06_subset_size_vs_validation_danger.png", note="Validation-only comparison.")

    scatter_validation_test(rows, "Ensemble validation/test safety consistency", "ensemble_07_validation_test_scatter.png")

    selected = sorted(
        rows,
        key=lambda row: (
            row["val_safety"]["dangerous_error_rate"],
            -row["val_safety"]["f1"],
            row["val_brier"],
        ),
    )[:15]
    selected.reverse()
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(selected))
    val = [row["val_safety"]["dangerous_error_rate"] * 100 for row in selected]
    test = [row["test_safety"]["dangerous_error_rate"] * 100 for row in selected]
    for i in range(len(selected)):
        ax.plot([val[i], test[i]], [i, i], color="#94a3b8", lw=1)
    ax.scatter(val, y, color=PALETTE["ensemble"], label="Validation at selected threshold", s=42)
    ax.scatter(test, y, color="#e76f51", marker="D", label="Test at same threshold", s=34)
    ax.axvline(2, color="#dc2626", ls="--", label="2% validation target")
    ax.set_yticks(y, [format_combo(r) for r in selected], fontsize=8)
    ax.set_xlabel("Dangerous-error rate (%)")
    ax.set_title("Ensemble safety-threshold transfer: top 15 on validation")
    ax.legend(fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "ensemble_08_safety_threshold_transfer.png")
    confusion_matrix_plot(rows, "ensemble")


def plot_bagging(bagging, ensemble):
    rows = [result_row(entry, "bagging") for entry in bagging["results"]]
    heatmap(
        rows,
        "dangerous_error_rate",
        "Bagging configurations: validation dangerous-error rate",
        "bagging_01_validation_danger_heatmap.png",
        "percent",
        "YlOrRd",
        0,
    )
    for row in rows:
        row["validation"]["test_danger_for_plot"] = row["test"]["dangerous_error_rate"]
    heatmap(
        rows,
        "test_danger_for_plot",
        "Bagging configurations: held-out test dangerous-error rate",
        "bagging_02_test_danger_heatmap.png",
        "percent",
        "YlOrRd",
        0,
    )
    heatmap(
        rows,
        "f1",
        "Bagging configurations: validation F1 at 0.5",
        "bagging_03_validation_f1_heatmap.png",
        "{:.3f}",
        "YlGn",
        0.9,
        1,
    )

    normal = ensemble["base_models"]
    singleton = {}
    for row in rows:
        if row["model_count"] == 1 and row["scheme"] == "uniform":
            singleton[row["models"][0]] = row
    models = list(normal)
    x = np.arange(len(models))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 6))
    for index, (split, color, label) in enumerate(
        [("validation", "#2878b5", "Normal validation"), ("bag_val", "#2a9d72", "Bagged validation"),
         ("test", "#e08b2c", "Normal test"), ("bag_test", "#e76f51", "Bagged test")]
    ):
        values = []
        for model in models:
            row = singleton[model]
            if split == "validation":
                rate = normal[model]["validation"]["dangerous_error_rate"]
            elif split == "bag_val":
                rate = row["validation"]["dangerous_error_rate"]
            elif split == "test":
                rate = normal[model]["test"]["dangerous_error_rate"]
            else:
                rate = row["test"]["dangerous_error_rate"]
            values.append(rate * 100)
        offset = (index - 1.5) * width
        ax.bar(x + offset, values, width, color=color, label=label)
    ax.set_xticks(x, [short_name(model) for model in models])
    ax.set_ylabel("Dangerous-error rate @ 0.5 (%)")
    ax.set_title("Standalone model vs five-member bagged model")
    ax.legend(ncols=2, fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "bagging_04_bagged_vs_normal_by_family.png")

    members = bagging["member_training"]
    families = list(dict.fromkeys(member["model"] for member in members))
    fig, ax = plt.subplots(figsize=(11, 6))
    for x, family in enumerate(families):
        group = [member for member in members if member["model"] == family]
        jitter = np.linspace(-0.16, 0.16, len(group))
        ax.scatter(x + jitter, [member["epochs_trained"] for member in group], color="#2878b5", alpha=0.8, s=55)
        ax.scatter(
            x + jitter,
            [member["best_epoch"] for member in group],
            marker="_",
            color="#d1495b",
            s=200,
            linewidths=2,
        )
    ax.set_xticks(range(len(families)), [short_name(name) for name in families])
    ax.set_ylabel("Epoch")
    ax.set_title("Bagged-member training duration and best epoch")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color="#2878b5", label="Epochs trained"),
            Line2D([], [], marker="_", linestyle="none", color="#d1495b", markersize=12, label="Best validation epoch"),
        ]
    )
    save(fig, ENSEMBLE_BAG_BOOST, "bagging_05_member_epochs_by_family.png", note="Member training records; no test metrics in this plot.")

    fig, ax = plt.subplots(figsize=(9, 7))
    for family_index, family in enumerate(families):
        group = [m for m in members if m["model"] == family]
        ax.scatter(
            [m["best_validation_metrics"]["conservative_error_rate"] * 100 for m in group],
            [m["best_validation_metrics"]["dangerous_error_rate"] * 100 for m in group],
            color=plt.cm.tab10(family_index),
            s=55,
            alpha=0.8,
            label=short_name(family),
        )
    ax.axhline(2, color="#dc2626", ls="--", label="2% dangerous-error reference")
    ax.set_xlabel("Conservative-error rate (%)")
    ax.set_ylabel("Dangerous-error rate (%)")
    ax.set_title("Member-level validation error trade-off")
    ax.legend(ncols=2, fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "bagging_06_member_validation_error_tradeoff.png", note="Each marker is one trained member.")

    scatter_validation_test(rows, "Bagging validation/test safety consistency", "bagging_07_validation_test_scatter.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    schemes = ["uniform", "inverse_brier", "optimized_brier"]
    offsets = {scheme: (i - 1) * 0.1 for i, scheme in enumerate(schemes)}
    for ax, scheme in zip(axes, schemes):
        chosen = [row for row in rows if row["scheme"] == scheme]
        for count in range(1, 6):
            group = [row for row in chosen if row["model_count"] == count]
            ax.scatter(
                [count + offsets[scheme]] * len(group),
                [row["validation"]["dangerous_error_rate"] * 100 for row in group],
                color=PALETTE[scheme],
                alpha=0.65,
                s=30,
            )
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Number of model families")
        ax.set_title(scheme.replace("_", " ").title())
        ax.grid(axis="y")
    axes[0].set_ylabel("Validation dangerous-error rate @ 0.5 (%)")
    fig.suptitle("Bagging composition size and validation safety", fontweight="bold")
    save(fig, ENSEMBLE_BAG_BOOST, "bagging_08_subset_size_vs_validation_danger.png", note="Validation-only comparison.")

    selected = sorted(
        rows,
        key=lambda row: (
            row["val_safety"]["dangerous_error_rate"],
            -row["val_safety"]["f1"],
            row["val_brier"],
        ),
    )[:15]
    selected.reverse()
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(selected))
    val = [row["val_safety"]["dangerous_error_rate"] * 100 for row in selected]
    test = [row["test_safety"]["dangerous_error_rate"] * 100 for row in selected]
    for i in range(len(selected)):
        ax.plot([val[i], test[i]], [i, i], color="#94a3b8", lw=1)
    ax.scatter(val, y, color=PALETTE["bagging"], label="Validation at selected threshold", s=42)
    ax.scatter(test, y, color="#e76f51", marker="D", label="Test at same threshold", s=34)
    ax.axvline(2, color="#dc2626", ls="--", label="2% validation target")
    ax.set_yticks(y, [format_combo(row) for row in selected], fontsize=8)
    ax.set_xlabel("Dangerous-error rate (%)")
    ax.set_title("Bagging safety-threshold transfer: top 15 on validation")
    ax.legend(fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "bagging_09_safety_threshold_transfer.png")
    confusion_matrix_plot(rows, "bagging")


def plot_boosting(boosting):
    rows = [result_row(entry, "boosting") for entry in boosting["results"]]
    candidates = boosting["candidate_pool"]
    selected_names = {candidate["name"] for candidate in boosting["selected_candidates"]}
    source_color = {
        "normal": PALETTE["normal_source"],
        "ensemble": PALETTE["ensemble"],
        "bagging": PALETTE["bagging"],
        "adaboost": PALETTE["adaboost"],
        "logit_gradient": PALETTE["logit_gradient"],
        "xgboost": PALETTE["xgboost"],
        "lightgbm": PALETTE["lightgbm"],
    }
    ordered_candidates = sorted(
        candidates,
        key=lambda item: item["validation_screen"]["metrics"]["f1"],
    )
    labels = [
        item["name"]
        .replace("graphsage", "SAGE")
        .replace("inverse_brier", "inv")
        .replace("optimized_brier", "opt")
        .replace("logit_gradient", "logit-grad")
        for item in ordered_candidates
    ]
    y = np.arange(len(ordered_candidates))
    colors = ["#8b5cf6"] * len(ordered_candidates)
    edges = ["#111827" if item["name"] in selected_names else "white" for item in ordered_candidates]
    widths = [1.3 if item["name"] in selected_names else 0.5 for item in ordered_candidates]
    fig, axes = plt.subplots(1, 3, figsize=(17, 11), sharey=True)
    measures = [
        ("f1", "Candidate-screen F1", 1),
        ("dangerous_error_rate", "Dangerous-error rate (%)", 100),
        ("brier_score", "Candidate-screen Brier score", 1),
    ]
    for ax, (measure, title, multiplier) in zip(axes, measures):
        if measure == "brier_score":
            values = [item["validation_screen"]["brier_score"] for item in ordered_candidates]
        elif measure == "f1":
            values = [item["validation_screen"]["metrics"]["f1"] for item in ordered_candidates]
        else:
            values = [
                item["validation_screen"]["metrics"]["dangerous_error_rate"] * multiplier
                for item in ordered_candidates
            ]
        ax.barh(y, values, color=colors, edgecolor=edges, linewidth=widths, alpha=0.88)
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_title(title)
        ax.grid(axis="x")
    axes[0].set_ylabel("Screened candidate (sorted by validation F1)")
    axes[0].invert_yaxis()
    axes[1].axvline(2, color="#dc2626", ls="--", lw=1)
    fig.suptitle("Boosting candidate screen: discrimination, safety, and calibration", fontweight="bold")
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_01_candidate_screen.png", note="All values are from candidate screening on validation data; black outlines mark candidates retained for the search.")

    top20 = ranked(rows)[:20]
    top20.reverse()
    fig, ax = plt.subplots(figsize=(12, 9))
    y = np.arange(len(top20))
    val = [row["validation"]["dangerous_error_rate"] * 100 for row in top20]
    test = [row["test"]["dangerous_error_rate"] * 100 for row in top20]
    for i, row in enumerate(top20):
        ax.plot([val[i], test[i]], [i, i], color="#94a3b8", lw=1)
        ax.scatter(val[i], i, color=PALETTE["boosting"], s=35, zorder=3)
        ax.scatter(test[i], i, color="#e76f51", marker="D", s=29, zorder=3)
    ax.set_yticks(y, [format_combo(row) for row in top20], fontsize=7.5)
    ax.set_xlabel("Dangerous-error rate @ 0.5 (%)")
    ax.set_title("Top 20 boosting configurations: validation vs test")
    ax.axvline(2, color="#dc2626", ls="--", label="2% reference")
    ax.legend(["Validation", "Test", "2% reference"], fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_02_top20_validation_test_danger.png")

    top20 = ranked(rows)[:20]
    top20.reverse()
    fig, ax = plt.subplots(figsize=(12, 9))
    y = np.arange(len(top20))
    val = [row["val_safety"]["dangerous_error_rate"] * 100 for row in top20]
    test = [row["test_safety"]["dangerous_error_rate"] * 100 for row in top20]
    for i in range(len(top20)):
        ax.plot([val[i], test[i]], [i, i], color="#94a3b8", lw=1)
    ax.scatter(val, y, color=PALETTE["boosting"], label="Validation at selected threshold", s=40)
    ax.scatter(test, y, color="#e76f51", marker="D", label="Test at same threshold", s=32)
    ax.axvline(2, color="#dc2626", ls="--", label="2% validation target")
    ax.set_yticks(y, [format_combo(row) for row in top20], fontsize=7.5)
    ax.set_xlabel("Dangerous-error rate (%)")
    ax.set_title("Safety-threshold transfer for validation Top 20")
    ax.legend(fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_03_top20_safety_threshold_transfer.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    for source in sorted({source for row in rows for source in (row["sources"] or [])}):
        group = [row for row in rows if row["sources"] and source in row["sources"]]
        ax.scatter(
            [row["validation"]["dangerous_error_rate"] * 100 for row in group],
            [row["val_brier"] for row in group],
            label=source.replace("_", " ").title(),
            alpha=0.48,
            s=27,
            color=source_color.get(source, "#64748b"),
        )
    ax.set_xlabel("Validation dangerous-error rate @ 0.5 (%)")
    ax.set_ylabel("Validation Brier score")
    ax.set_title("Boosting safety and probability-calibration trade-off")
    ax.legend(fontsize=8, ncols=2)
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_04_validation_danger_vs_brier.png", note="Validation-only comparison; lower is better on both axes.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel, title in [
        (axes[0], "dangerous_error_rate", "Validation dangerous-error rate (%)", "Safety by model count"),
        (axes[1], "f1", "Validation F1", "F1 by model count"),
    ]:
        for count in sorted({row["model_count"] for row in rows}):
            group = [row for row in rows if row["model_count"] == count]
            values = [row["validation"][metric] * (100 if metric == "dangerous_error_rate" else 1) for row in group]
            jitter = np.linspace(-0.14, 0.14, len(group))
            ax.scatter(count + jitter, values, alpha=0.36, s=22, color=PALETTE["boosting"])
            ax.scatter(count, np.median(values), marker="D", s=55, color="#e76f51", zorder=3)
        ax.set_xticks(sorted({row["model_count"] for row in rows}))
        ax.set_xlabel("Number of blended candidates")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    fig.suptitle("Boosting blend size versus validation metrics", fontweight="bold")
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_05_blend_size_metrics.png", note="Orange diamonds mark the median at each blend size.")

    schemes = ["uniform", "inverse_brier", "optimized_brier"]
    fig, ax = plt.subplots(figsize=(9, 6))
    data = [[row["val_brier"] for row in rows if row["scheme"] == scheme] for scheme in schemes]
    bp = ax.boxplot(data, tick_labels=[scheme.replace("_", " ").title() for scheme in schemes], patch_artist=True, showmeans=True)
    for box, scheme in zip(bp["boxes"], schemes):
        box.set_facecolor(PALETTE[scheme])
        box.set_alpha(0.72)
    ax.set_ylabel("Validation Brier score")
    ax.set_title("Boosting validation calibration by weighting scheme")
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_06_brier_by_weight_scheme.png", note="Validation-only comparison.")

    counts = Counter(
        source
        for row in ranked(rows)[:20]
        for source in (row["sources"] or [])
    )
    names = [name for name, _ in counts.most_common()]
    values = [counts[name] for name in names]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([name.replace("_", " ").title() for name in names], values, color=[source_color.get(n, "#64748b") for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("Occurrences across validation Top 20 configurations")
    ax.set_title("Components appearing most often in boosting Top 20")
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_07_top20_component_frequency.png", note="Repeated weightings of one subset count as separate configurations.")

    methods = ["adaboost", "logit_gradient"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, method in zip(axes, methods):
        records = [item for item in boosting["neural_training"] if item["method"] == method and item.get("stages")]
        for item in records:
            stages = item["stages"]
            ax.plot(
                [stage["stage"] for stage in stages],
                [stage["best_validation_metrics"]["dangerous_error_rate"] * 100 for stage in stages],
                marker="o",
                label=short_name(item["architecture"]),
            )
        ax.axhline(2, color="#dc2626", ls="--", lw=1)
        ax.set_title(method.replace("_", " ").title())
        ax.set_xlabel("Boosting stage")
        ax.grid(True)
    axes[0].set_ylabel("Stage best-validation dangerous-error rate (%)")
    axes[1].legend(fontsize=8, ncols=2)
    fig.suptitle("Neural boosting stage progression", fontweight="bold")
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_08_neural_stage_danger.png", note="These are stage-level validation checkpoints, not the blended test result.")

    ada_stages = [
        (item, stage)
        for item in boosting["neural_training"]
        if item["method"] == "adaboost"
        for stage in item.get("stages", [])
        if "alpha" in stage and "weighted_error" in stage
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    for architecture in sorted({item["architecture"] for item, _ in ada_stages}):
        group = [(item, stage) for item, stage in ada_stages if item["architecture"] == architecture]
        ax.plot(
            [stage["stage"] for _, stage in group],
            [stage["alpha"] for _, stage in group],
            marker="o",
            label=short_name(architecture),
        )
    ax.set_xlabel("AdaBoost stage")
    ax.set_ylabel("Learner weight (alpha)")
    ax.set_title("AdaBoost learner weights by neural architecture")
    ax.legend(ncols=2, fontsize=8)
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_09_adaboost_stage_weights.png", note="Only AdaBoost stages with a recorded alpha are shown.")

    top_rows = ranked(rows)[:20]
    component_counts = Counter(
        f"{source}:{model}"
        for row in top_rows
        for model, source in zip(row["models"], row["sources"] or ["candidate"] * len(row["models"]))
    )
    comps = [name for name, _ in component_counts.most_common()]
    vals = [component_counts[name] for name in comps]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(comps, vals, color="#8b5cf6")
    ax.invert_yaxis()
    ax.set_xlabel("Occurrences in validation Top 20")
    ax.set_title("Boosting Top 20: component representation")
    save(fig, ENSEMBLE_BAG_BOOST, "boosting_10_top20_model_composition.png", note="Configurations can include candidates from different model sources.")
    confusion_matrix_plot(rows, "boosting")


def champion_rows(normal, ensemble, bagging, boosting):
    candidates = {
        "normal": normal,
        "ensemble": [row for row in ensemble if row["model_count"] > 1],
        "bagging": [row for row in bagging if row["model_count"] > 1],
        "boosting": [row for row in boosting if row["model_count"] > 1],
    }
    winners = {kind: ranked(rows)[0] for kind, rows in candidates.items()}
    top_five = {kind: ranked(rows)[:5] for kind, rows in candidates.items()}
    return winners, top_five


def plot_all_comparisons(winners, top_five):
    kinds = ["normal", "ensemble", "bagging", "boosting"]
    names = ["Normal", "Ensemble", "Bagging", "Boosting"]

    def paired_champions(metric, title, ylabel, filename, percent=False):
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(kinds))
        width = 0.34
        validation = [winners[kind]["validation"][metric] for kind in kinds]
        test = [winners[kind]["test"][metric] for kind in kinds]
        multiplier = 100 if percent else 1
        bars1 = ax.bar(x - width / 2, np.array(validation) * multiplier, width, label="Validation", color="#2878b5")
        bars2 = ax.bar(x + width / 2, np.array(test) * multiplier, width, label="Test (descriptive)", color="#e08b2c")
        ax.set_xticks(x, names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        if percent:
            ax.axhline(2, color="#dc2626", ls="--", lw=1, label="2% reference")
        for bars, values in ((bars1, validation), (bars2, test)):
            labels = [f"{value * multiplier:.2f}%" if percent else f"{value:.3f}" for value in values]
            ax.bar_label(bars, labels=labels, padding=2, fontsize=8)
        save(fig, ALL_MODELS, filename)

    paired_champions("dangerous_error_rate", "Best multi-model result per family: dangerous errors", "Dangerous-error rate @ 0.5 (%)", "all_01_family_champions_danger.png", True)
    paired_champions("f1", "Best multi-model result per family: F1", "F1 @ 0.5", "all_02_family_champions_f1.png")
    paired_champions("accuracy", "Best multi-model result per family: accuracy", "Accuracy @ 0.5", "all_03_family_champions_accuracy.png")
    paired_champions("auc_roc", "Best multi-model result per family: ROC-AUC", "ROC-AUC summary score", "all_04_family_champions_auc.png")

    fig, ax = plt.subplots(figsize=(10, 7))
    markers = {"normal": "o", "ensemble": "s", "bagging": "^", "boosting": "D"}
    for kind in kinds:
        group = top_five[kind]
        ax.scatter(
            [row["validation"]["dangerous_error_rate"] * 100 for row in group],
            [row["test"]["dangerous_error_rate"] * 100 for row in group],
            color=PALETTE[kind],
            marker=markers[kind],
            s=75,
            label=kind.title(),
            alpha=0.82,
        )
        for index, row in enumerate(group):
            if index < 2:
                ax.annotate(kind[:1].upper() + str(index + 1), (row["validation"]["dangerous_error_rate"] * 100, row["test"]["dangerous_error_rate"] * 100), xytext=(4, 4), textcoords="offset points", fontsize=7)
    limit = max(
        row[split]["dangerous_error_rate"] * 100
        for kind in kinds
        for row in top_five[kind]
        for split in ("validation", "test")
    ) * 1.1
    ax.plot([0, limit], [0, limit], color="#64748b", ls=":", label="Equal validation/test")
    ax.axvline(2, color="#dc2626", ls="--", lw=1)
    ax.axhline(2, color="#dc2626", ls="--", lw=1)
    ax.set_xlim(left=0, right=limit)
    ax.set_ylim(bottom=0, top=limit)
    ax.set_xlabel("Validation dangerous-error rate @ 0.5 (%)")
    ax.set_ylabel("Test dangerous-error rate @ 0.5 (%)")
    ax.set_title("Validation-to-test safety consistency: top five per family")
    ax.legend(fontsize=8, ncols=2)
    save(fig, ALL_MODELS, "all_05_validation_test_safety_scatter.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(kinds))
    width = 0.34
    val = [winners[kind]["val_brier"] for kind in kinds]
    test = [winners[kind]["test_brier"] for kind in kinds]
    ax.bar(x - width / 2, val, width, label="Validation", color="#2878b5")
    ax.bar(x + width / 2, test, width, label="Test (descriptive)", color="#e08b2c")
    ax.set_xticks(x, names)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Probability calibration for each family champion")
    ax.legend()
    save(fig, ALL_MODELS, "all_06_family_champions_brier.png")

    safe_kinds = ["ensemble", "bagging", "boosting"]
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(safe_kinds))
    width = 0.34
    val = [winners[kind]["val_safety"]["dangerous_error_rate"] * 100 for kind in safe_kinds]
    test = [winners[kind]["test_safety"]["dangerous_error_rate"] * 100 for kind in safe_kinds]
    ax.bar(positions - width / 2, val, width, label="Validation at selected threshold", color="#2878b5")
    ax.bar(positions + width / 2, test, width, label="Test at same threshold", color="#e08b2c")
    ax.axhline(2, color="#dc2626", ls="--", label="2% validation target")
    ax.set_xticks(positions, [kind.title() for kind in safe_kinds])
    ax.set_ylabel("Dangerous-error rate (%)")
    ax.set_title("Does validation-selected safety transfer to test?")
    ax.legend(fontsize=8)
    save(fig, ALL_MODELS, "all_07_safety_threshold_transfer.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    for kind in kinds:
        row = winners[kind]
        ax.scatter(
            row["test"]["conservative_error_rate"] * 100,
            row["test"]["dangerous_error_rate"] * 100,
            color=PALETTE[kind],
            marker=markers[kind],
            s=110,
            label=kind.title(),
        )
        ax.annotate(kind.title(), (row["test"]["conservative_error_rate"] * 100, row["test"]["dangerous_error_rate"] * 100), xytext=(5, 5), textcoords="offset points")
    ax.axhline(2, color="#dc2626", ls="--", label="2% dangerous-error reference")
    ax.set_xlabel("Test conservative-error rate (%)")
    ax.set_ylabel("Test dangerous-error rate (%)")
    ax.set_title("Test error trade-off for family champions")
    ax.legend(fontsize=8)
    save(fig, ALL_MODELS, "all_08_test_error_tradeoff.png")

    top_rows = [row for kind in kinds for row in top_five[kind]]
    top_rows.sort(key=lambda row: row["validation"]["dangerous_error_rate"], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 9))
    y = np.arange(len(top_rows))
    for index, row in enumerate(top_rows):
        val = row["validation"]["dangerous_error_rate"] * 100
        test = row["test"]["dangerous_error_rate"] * 100
        ax.plot([val, test], [index, index], color="#94a3b8", lw=1)
        ax.scatter(val, index, color=PALETTE[row["kind"]], s=36)
        ax.scatter(test, index, color="#e76f51", marker="D", s=28)
    ax.set_yticks(y, [format_combo(row) for row in top_rows], fontsize=7.5)
    ax.set_xlabel("Dangerous-error rate @ 0.5 (%)")
    ax.set_title("Top five validation-ranked configurations per family")
    ax.axvline(2, color="#dc2626", ls="--", label="2% reference")
    ax.legend(["Validation", "Test", "2% reference"], fontsize=8)
    save(fig, ALL_MODELS, "all_09_top20_validation_test_danger.png")

    fig, ax = plt.subplots(figsize=(10, 7))
    for kind in kinds:
        group = top_five[kind]
        ax.scatter(
            [row["validation"]["dangerous_error_rate"] * 100 for row in group],
            [row["validation"]["f1"] for row in group],
            color=PALETTE[kind],
            marker=markers[kind],
            s=65,
            label=kind.title(),
            alpha=0.82,
        )
    ax.set_xlabel("Validation dangerous-error rate @ 0.5 (%)")
    ax.set_ylabel("Validation F1")
    ax.set_title("Validation safety–F1 trade-off for top configurations")
    ax.legend()
    save(fig, ALL_MODELS, "all_10_validation_safety_vs_f1.png", note="Validation-only comparison; lower dangerous error and higher F1 are preferred.")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    metrics = [
        ("dangerous_error_rate", "Dangerous-error rate (%)", 100),
        ("f1", "F1", 1),
        ("auc_roc", "ROC-AUC summary", 1),
        ("brier", "Brier score (lower is better)", 1),
    ]
    for ax, (metric, label, factor) in zip(axes.flat, metrics):
        y = np.arange(len(kinds))
        if metric == "brier":
            validation = [winners[kind]["val_brier"] for kind in kinds]
            test = [winners[kind]["test_brier"] for kind in kinds]
        else:
            validation = [winners[kind]["validation"][metric] * factor for kind in kinds]
            test = [winners[kind]["test"][metric] * factor for kind in kinds]
        for index in range(len(kinds)):
            ax.plot([validation[index], test[index]], [index, index], color="#94a3b8", lw=1)
        ax.scatter(validation, y, color="#2878b5", label="Validation" if ax is axes[0, 0] else None, s=40)
        ax.scatter(test, y, color="#e08b2c", label="Test" if ax is axes[0, 0] else None, marker="D", s=35)
        ax.set_yticks(y, names)
        ax.set_xlabel(label)
        ax.set_title(label)
        ax.grid(axis="x")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Family-champion metric profile (separate scales)", fontweight="bold")
    save(fig, ALL_MODELS, "all_11_family_champion_metric_profile.png")

    baseline = winners["normal"]["validation"]["dangerous_error_rate"] * 100
    fig, ax = plt.subplots(figsize=(9, 6))
    improvements = [(winners[kind]["validation"]["dangerous_error_rate"] * 100) - baseline for kind in kinds]
    bars = ax.bar(names, improvements, color=[PALETTE[kind] for kind in kinds])
    ax.axhline(0, color="#334155", lw=1)
    ax.set_ylabel("Change in validation dangerous-error rate vs best normal (percentage points)")
    ax.set_title("Validation safety change versus the best normal model")
    ax.bar_label(bars, fmt="%+.2f", padding=3)
    save(fig, ALL_MODELS, "all_12_validation_safety_delta_vs_normal.png", note="Negative values mean lower dangerous-error rate than the selected normal champion.")

    selected = [row for kind in kinds for row in top_five[kind]]
    fig, ax = plt.subplots(figsize=(10, 7))
    for kind in kinds:
        group = [row for row in selected if row["kind"] == kind]
        ax.scatter(
            [row["validation"]["dangerous_error_rate"] * 100 for row in group],
            [row["test"]["dangerous_error_rate"] * 100 for row in group],
            color=PALETTE[kind],
            marker=markers[kind],
            s=65,
            label=kind.title(),
            alpha=0.8,
        )
    ax.plot([0, 15], [0, 15], color="#64748b", ls=":")
    ax.axhline(2, color="#dc2626", ls="--")
    ax.axvline(2, color="#dc2626", ls="--")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 15)
    ax.set_xlabel("Validation dangerous-error rate (%)")
    ax.set_ylabel("Test dangerous-error rate (%)")
    ax.set_title("Generalization gap for the top five per family")
    ax.legend(ncols=2)
    save(fig, ALL_MODELS, "all_13_top20_generalization_gap.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    for kind in kinds:
        group = top_five[kind]
        ax.scatter(
            [row["model_count"] for row in group],
            [row["validation"]["dangerous_error_rate"] * 100 for row in group],
            color=PALETTE[kind],
            marker=markers[kind],
            s=65,
            label=kind.title(),
        )
    ax.set_xticks(range(1, max(row["model_count"] for row in selected) + 1))
    ax.set_xlabel("Number of component models")
    ax.set_ylabel("Validation dangerous-error rate @ 0.5 (%)")
    ax.set_title("Model-combination size versus validation safety")
    ax.legend()
    save(fig, ALL_MODELS, "all_14_model_count_vs_validation_safety.png", note="Normal models have one component; ensemble, bagging, and boosting champions use multiple components.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title, factor in [
        (axes[0], "dangerous_error_rate", "Validation danger", 100),
        (axes[1], "f1", "Validation F1", 1),
    ]:
        for kind in kinds:
            group = top_five[kind]
            values = [row["validation"][metric] * factor for row in group]
            ax.boxplot(
                [values],
                positions=[kinds.index(kind)],
                widths=0.55,
                patch_artist=True,
                boxprops={"facecolor": PALETTE[kind], "alpha": 0.55},
                medianprops={"color": "#111827", "linewidth": 1.5},
            )
            jitter = np.linspace(-0.09, 0.09, len(group))
            ax.scatter(
                kinds.index(kind) + jitter,
                values,
                color=PALETTE[kind],
                s=30,
                zorder=3,
            )
        ax.set_xticks(range(len(kinds)), names)
        ax.set_title(title)
        ax.grid(axis="y")
    axes[0].set_ylabel("Dangerous-error rate (%)")
    axes[1].set_ylabel("F1")
    fig.suptitle("Spread among the top five validation-ranked results", fontweight="bold")
    save(fig, ALL_MODELS, "all_15_top5_within_family_spread.png", note="This describes the selected top-five sets; it is not a statistical confidence interval.")

    appearances = {kind: Counter() for kind in kinds}
    for kind in kinds:
        for row in top_five[kind]:
            sources = row["sources"] or ["normal"] * len(row["models"])
            for source, model in zip(sources, row["models"]):
                appearances[kind][f"{source}:{model}"] += 1
    components = sorted({component for count in appearances.values() for component in count})
    fig, ax = plt.subplots(figsize=(11, max(6, len(components) * 0.36)))
    left = np.zeros(len(components))
    for kind in kinds:
        values = np.array([appearances[kind][component] for component in components])
        ax.barh(components, values, left=left, color=PALETTE[kind], label=kind.title())
        left += values
    ax.invert_yaxis()
    ax.set_xlabel("Component appearances across top five configurations per family")
    ax.set_title("Which model components recur among family leaders?")
    ax.legend()
    save(fig, ALL_MODELS, "all_16_top_component_frequency.png", note="A component can appear multiple times because distinct weighting schemes are separate configurations.")


def main():
    style()
    ensemble_report = load_report("ensemble_results.json")
    bagging_report = load_report("bagging_results.json")
    boosting_report = load_report("boosting_results.json")

    ensemble_rows = [result_row(entry, "ensemble") for entry in ensemble_report["results"]]
    bagging_rows = [result_row(entry, "bagging") for entry in bagging_report["results"]]
    boosting_rows = [result_row(entry, "boosting") for entry in boosting_report["results"]]
    normal = normal_rows(ensemble_report)

    plot_ensemble(ensemble_report)
    plot_bagging(bagging_report, ensemble_report)
    plot_boosting(boosting_report)
    winners, top_five = champion_rows(normal, ensemble_rows, bagging_rows, boosting_rows)
    plot_all_comparisons(winners, top_five)

    ensemble_count = len(list(ENSEMBLE_BAG_BOOST.glob("*.png")))
    all_count = len(list(ALL_MODELS.glob("*.png")))
    expected = (30, 16)
    actual = (ensemble_count, all_count)
    if actual != expected:
        raise RuntimeError(f"Expected {expected[0]} experiment plots and {expected[1]} cross-family plots; generated {actual}.")
    print(f"Generated {ensemble_count} experiment plots in {ENSEMBLE_BAG_BOOST}")
    print(f"Generated {all_count} cross-family plots in {ALL_MODELS}")
    for kind, row in winners.items():
        print(
            f"{kind} champion: {format_combo(row)} "
            f"(validation dangerous-error={row['validation']['dangerous_error_rate']:.4%})"
        )


if __name__ == "__main__":
    main()
