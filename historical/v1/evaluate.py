"""Sample a tile-grouped cohort, train CPU classifiers and export held-out results."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree, from_wkt
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, balanced_accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import FEATURES, SEED, geographic_bounds_valid, write_csv

PRIMARY = "random_forest"


def geometry_groups(geometries, tiles):
    """Keep tiles together if they share substantially overlapping footprints."""
    parent = {tile: tile for tile in tiles}

    def root(tile):
        while tile != parent[tile]:
            tile = parent[tile]
        return tile

    overlap_pairs = 0
    for i, j in STRtree(geometries).query(geometries, predicate="intersects").T:
        if i >= j or tiles[i] == tiles[j]:
            continue
        a, b = geometries[i], geometries[j]
        if a.intersection(b).area >= 0.2 * min(a.area, b.area):
            first, second = sorted((root(tiles[i]), root(tiles[j])))
            parent[second] = first
            overlap_pairs += 1
    groups = np.array([root(tile) for tile in tiles])
    return groups, overlap_pairs


def cohort(y, groups, size):
    if size > len(y) or size < 10:
        raise ValueError(f"Cohort size must be between 10 and {len(y)}")
    test_size = round(0.2 * size)
    targets = (size - test_size, test_size)
    splitter = GroupShuffleSplit(n_splits=256, test_size=0.2, random_state=SEED)
    candidates = ((train, test) for train, test in splitter.split(y, y, groups)
                  if all(len(partition) >= target and 0 < round(target * y[partition].mean()) < target
                         for partition, target in zip((train, test), targets)))
    prevalence = y.mean()
    # Choose coverage and class prevalence using labels only, before any fitting.
    best = min(candidates, key=lambda pair:
        abs(len(pair[1]) / len(y) - 0.2)
        + abs(y[pair[0]].mean() - prevalence)
        + abs(y[pair[1]].mean() - prevalence), default=None)
    if best is None:
        raise ValueError("No grouped split can supply this cohort size with both classes")
    rng = np.random.default_rng(SEED)
    # Preserve each partition's observed class proportions in the smaller cohort.
    result = []
    for partition, count in zip(best, targets):
        positive = round(count * y[partition].mean())
        selections = [
            rng.choice(partition[y[partition] == label], n, replace=False)
            for label, n in ((0, count - positive), (1, positive))
        ]
        subset = np.sort(np.concatenate(selections))
        if len(np.unique(y[subset])) != 2:
            raise ValueError("Both classes must be represented after sampling")
        result.append(subset)
    return result


def export_predictions(path, records, geometries, actual, prediction, probability):
    features = []
    for row, geometry, truth, estimate, score in zip(
        records, geometries, actual, prediction, probability, strict=True
    ):
        properties = {
            "building_id": row["building_id"], "tile_id": row["tile_id"],
            "source_label": row["source_label"],
            "actual_damage": "damaged" if truth else "undamaged",
            "predicted_damage": "damaged" if estimate else "undamaged",
            "damage_probability": float(score), "correct": int(truth == estimate),
            "model": PRIMARY,
        }
        features.append({"type": "Feature", "geometry": mapping(orient(geometry, sign=1)),
                         "properties": properties})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                               allow_nan=False, separators=(",", ":")) + "\n")
    exported = json.loads(path.read_text())
    if "crs" in exported or len(exported["features"]) != len(records):
        raise ValueError("Unexpected GeoJSON CRS override or feature count")
    for feature, source, record in zip(exported["features"], geometries, records, strict=True):
        geometry = shape(feature["geometry"])
        if (geometry.geom_type != "Polygon" or not geometry.is_valid
                or not geographic_bounds_valid(geometry) or not geometry.equals(source)
                or feature["properties"]["building_id"] != record["building_id"]
                or not 0 <= feature["properties"]["damage_probability"] <= 1):
            raise ValueError(f"Invalid exported feature: {record['building_id']}")


def fit_evaluate(out, size):
    with (out / "eligible_buildings.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    y = np.array([int(row["actual_damage"]) for row in rows])
    tiles = np.array([row["tile_id"] for row in rows])
    geometries = from_wkt([row["geographic_wkt"] for row in rows])
    groups, overlap_pairs = geometry_groups(geometries, tiles)
    train, test = cohort(y, groups, size)
    if set(groups[train]) & set(groups[test]) or set(tiles[train]) & set(tiles[test]):
        raise ValueError("Group leakage across splits")
    write_csv(out / "building_features.csv", [
        {**rows[i], "split": name, "split_group": groups[i]}
        for name, indices in (("train", train), ("test", test)) for i in indices
    ])
    centers = np.array([(geom.centroid.x, geom.centroid.y) for geom in geometries])
    # Local approximation for a proximity diagnostic, in metres.
    centers *= [111320 * np.cos(np.deg2rad(centers[:, 1].mean())), 111320]
    nearest, _ = cKDTree(centers[train]).query(centers[test])
    summary = {
        "random_seed": SEED, "overlap_pairs_grouped": overlap_pairs,
        "test_nearest_train_min_m_approx": float(nearest.min()),
        "test_within_100m_of_training": int((nearest < 100).sum()),
        "eligible_classes": dict(Counter(y.tolist())),
        "splits": {name: {"buildings": len(indices), "tiles": len(set(tiles[indices])),
                          "damaged": int(y[indices].sum())}
                   for name, indices in (("train", train), ("test", test))},
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    x = np.array([[float(row[feature]) for feature in FEATURES] for row in rows])
    if not np.isfinite(x).all():
        raise ValueError("Missing or non-finite feature values")
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        PRIMARY: RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED, n_jobs=1),
    }
    metrics, errors = [], []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for (name, model), ax in zip(models.items(), axes, strict=True):
        model.fit(x[train], y[train])
        pred = model.predict(x[test])
        precision, recall, f1, _ = precision_recall_fscore_support(
            y[test], pred, average="binary", zero_division=0)
        matrix = confusion_matrix(y[test], pred, labels=[0, 1])
        tn, fp, fn, tp = map(int, matrix.ravel())
        metrics.append({"model": name, "balanced_accuracy": balanced_accuracy_score(y[test], pred),
                        "precision": precision, "recall": recall, "f1": f1,
                        "tn": tn, "fp": fp, "fn": fn, "tp": tp})
        ConfusionMatrixDisplay(matrix, display_labels=["Undamaged", "Damaged"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d", im_kw={"vmin": 0, "vmax": len(test)})
        ax.set_title(name.replace("_", " ").title())
        for label in sorted({rows[i]["source_label"] for i in test}):
            mask = np.array([rows[i]["source_label"] == label for i in test])
            errors.append({"model": name, "source_label": label, "support": int(mask.sum()),
                           "errors": int((pred[mask] != y[test][mask]).sum())})
        if name == PRIMARY:
            prob = model.predict_proba(x[test])[:, list(model.classes_).index(1)]
            export_predictions(out / "held_out_predictions.geojson",
                               [rows[i] for i in test], geometries[test], y[test], pred, prob)

    fig.savefig(out / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    write_csv(out / "model_metrics.csv", metrics)
    write_csv(out / "errors_by_source_label.csv", errors)

    importance = permutation_importance(models[PRIMARY], x[test], y[test],
                                        scoring="balanced_accuracy", n_repeats=10,
                                        random_state=SEED, n_jobs=1)
    order = np.argsort(-importance.importances_mean)
    write_csv(out / "forest_permutation_importance.csv", [
        {"feature": FEATURES[i], "mean_drop_balanced_accuracy": importance.importances_mean[i],
         "sd_drop": importance.importances_std[i]} for i in order
    ])
    top = order[:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh([FEATURES[i].replace("_", " ") for i in top], importance.importances_mean[top],
            xerr=importance.importances_std[top], color="#286965", ecolor="#333333", capsize=3)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Mean drop in held-out balanced accuracy")
    ax.set_title("Random Forest permutation importance")
    fig.savefig(out / "forest_permutation_importance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--size", type=int, default=4000)
    args = parser.parse_args()
    fit_evaluate(args.out, args.size)
