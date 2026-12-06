"""Evaluate the interior Florence buildings using their frozen historical split."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree, centroid, from_wkt, get_coordinates, total_bounds, transform
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, balanced_accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import FEATURES, SEED, geographic_bounds_valid, write_csv

METRICS = ("balanced_accuracy", "precision", "recall", "f1")
FOREST = "random_forest"
BUFFER_METRES = 500


def read_by_id(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["building_id"]: row for row in rows}
    if len(by_id) != len(rows) or not rows or "" in by_id:
        raise ValueError(f"Expected distinct, nonempty building IDs in {path}")
    return by_id


def frozen_cohort(manifest_path, eligible_path):
    manifest = read_by_id(manifest_path)
    eligible = read_by_id(eligible_path)
    rows = []
    for uid, original in manifest.items():
        if uid not in eligible:
            continue
        row = eligible[uid]
        if (row["tile_id"] != original["tile_id"] or row["actual_damage"] != original["actual_damage"]
                or original["split"] not in {"train", "test"}):
            raise ValueError(f"Revised record disagrees with the split manifest: {uid}")
        rows.append({**row, "split": original["split"], "cv_fold": ""})
    return rows


def check_spatial_separation(geometries, tiles):
    # Fix a Carolina reference point so validation distances do not depend on held-out locations.
    origin = np.array([-78.5, 34.0])
    metres_per_degree = 111320 * np.array([np.cos(np.radians(origin[1])), 1.0])
    metric = transform(geometries, lambda xy: (xy - origin) * metres_per_degree)
    left, right = STRtree(metric).query(metric, predicate="dwithin", distance=1.0)
    candidates = (left < right) & (tiles[left] != tiles[right])
    if candidates.any():
        raise ValueError("Cross-tile footprints within one metre require review for duplicate roofs")
    return get_coordinates(centroid(metric))


def scores(y, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {"balanced_accuracy": balanced_accuracy_score(y, predicted),
            "precision": precision, "recall": recall, "f1": f1,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def check_split(train, validation, y, tiles):
    if set(tiles[train]) & set(tiles[validation]):
        raise ValueError("A tile appears on both sides of the split")
    if set(y[train]) != {0, 1} or set(y[validation]) != {0, 1}:
        raise ValueError("Both classes must be present on each side of the split")


def cross_validate(x, y, tiles, centers, models, out):
    """All arrays passed here contain only historical training rows."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    assignments = np.zeros(len(y), dtype=int)
    results = []
    for fold, (train, val) in enumerate(folds.split(x, y, tiles), 1):
        assignments[val] = fold
        distance, _ = cKDTree(centers[val]).query(centers[train])
        # Validation buildings stay fixed. Only nearby fold-training buildings are removed.
        for radius in (0, BUFFER_METRES):
            keep = np.ones(len(train), dtype=bool) if radius == 0 else distance > radius
            selected = train[keep]
            check_split(selected, val, y, tiles)
            minimum = float(distance[keep].min())
            if minimum <= radius:
                raise ValueError("A retained training centroid violates the separation distance")
            for name, model in models.items():
                if radius and name != FOREST:
                    continue
                model.fit(x[selected], y[selected])
                results.append({
                    "model": name, "buffer_m": radius, "fold": fold,
                    "train_n": len(selected), "train_removed": len(train) - len(selected),
                    "train_tiles": len(set(tiles[selected])), "train_damaged": int(y[selected].sum()),
                    "validation_n": len(val), "validation_tiles": len(set(tiles[val])),
                    "validation_damaged": int(y[val].sum()), "min_separation_m": minimum,
                    **scores(y[val], model.predict(x[val])),
                })
    if (assignments == 0).any():
        raise ValueError("Training rows missing a validation fold")
    write_csv(out / "cv_folds.csv", results)
    summaries = []
    for name, radius in dict.fromkeys((r["model"], r["buffer_m"]) for r in results):
        fold_rows = [r for r in results if (r["model"], r["buffer_m"]) == (name, radius)]
        summary = {"model": name, "buffer_m": radius, "folds": len(fold_rows)}
        for metric in METRICS:
            values = [r[metric] for r in fold_rows]
            summary[metric + "_mean"] = float(np.mean(values))
            summary[metric + "_sd"] = float(np.std(values, ddof=1))
        summaries.append(summary)
    write_csv(out / "cv_summary.csv", summaries)
    return assignments


def export_predictions(path, rows, geometries, predicted, probabilities):
    features = []
    errors = {(1, 1): "TP", (1, 0): "FN", (0, 1): "FP", (0, 0): "TN"}
    for row, geometry, estimate, score in zip(rows, geometries, predicted, probabilities, strict=True):
        truth = int(row["actual_damage"])
        if row["split"] != "test" or estimate not in {0, 1} or not 0 <= score <= 1:
            raise ValueError("Unexpected held-out prediction")
        props = {
            "building_id": row["building_id"], "tile_id": row["tile_id"],
            "source_label": row["source_label"],
            "actual_damage": "damaged" if truth else "undamaged",
            "predicted_damage": "damaged" if estimate else "undamaged",
            "damage_probability": float(score), "correct": int(estimate == truth),
            "error_type": errors[truth, estimate], "model": FOREST,
        }
        features.append({"type": "Feature", "properties": props,
                         "geometry": mapping(orient(geometry, sign=1))})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                               allow_nan=False, separators=(",", ":")) + "\n")
    saved = json.loads(path.read_text())
    if saved["type"] != "FeatureCollection" or "crs" in saved:
        raise ValueError("Unexpected GeoJSON type or CRS override")
    # Compare every record with its model output and geographic source after round-trip.
    for record, expected, source in zip(saved["features"], features, geometries, strict=True):
        geom = shape(record["geometry"])
        if (record["properties"] != expected["properties"] or geom.geom_type != "Polygon"
                or geom.is_empty or not geom.is_valid or not geographic_bounds_valid(geom)
                or not geom.equals(source)):
            raise ValueError(f"Invalid GeoJSON feature: {expected['properties']['building_id']}")
    west, south, east, north = total_bounds(geometries)
    # This broad Carolina extent also detects an accidental latitude/longitude swap.
    if not (-82 < west < east < -75 and 32 < south < north < 37):
        raise ValueError("Unexpected extent for the Florence export")
    return [west, south, east, north]


def evaluate(out, manifest_path):
    rows = frozen_cohort(manifest_path, out / "eligible_buildings.csv")
    x = np.array([[float(row[name]) for name in FEATURES] for row in rows])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite predictor values")
    y = np.array([int(row["actual_damage"]) for row in rows])
    tiles = np.array([row["tile_id"] for row in rows])
    split = np.array([row["split"] for row in rows])
    train, test = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
    check_split(train, test, y, tiles)
    geometries = from_wkt([row["geographic_wkt"] for row in rows])
    centers = check_spatial_separation(geometries, tiles)
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        FOREST: RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED, n_jobs=1),
    }

    folds = cross_validate(x[train], y[train], tiles[train], centers[train], models, out)
    for index, fold in zip(train, folds, strict=True):
        rows[index]["cv_fold"] = int(fold)
    write_csv(out / "building_features.csv", rows)

    metrics = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for (name, model), ax in zip(models.items(), axes, strict=True):
        # Refit once on all retained training rows; this partition was observed in v1.
        model.fit(x[train], y[train])
        predicted = model.predict(x[test])
        metrics.append({"model": name, **scores(y[test], predicted)})
        ConfusionMatrixDisplay.from_predictions(
            y[test], predicted, labels=[0, 1], display_labels=["Undamaged", "Damaged"],
            ax=ax, colorbar=False, cmap="Blues", values_format="d",
            im_kw={"vmin": 0, "vmax": len(test)})
        ax.set_title(name.replace("_", " ").title())
        if name == FOREST:
            probability = model.predict_proba(x[test])[:, list(model.classes_).index(1)]
            extent = export_predictions(out / "held_out_predictions.geojson",
                [rows[i] for i in test], geometries[test], predicted, probability)
            # Training-only impurity importance is descriptive and depends on correlated predictors.
            importance = sorted(zip(FEATURES, model.feature_importances_), key=lambda pair: -pair[1])
            write_csv(out / "forest_importance.csv", [
                {"feature": feature, "mean_decrease_impurity": value} for feature, value in importance])
    fig.suptitle("Previously observed Florence holdout")
    fig.savefig(out / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    write_csv(out / "historical_holdout_metrics.csv", metrics)
    nearest, _ = cKDTree(centers[train]).query(centers[test])
    summary = {
        "seed": SEED, "cross_tile_footprints_within_1m": 0,
        "holdout_min_train_distance_m": float(nearest.min()),
        "holdout_median_train_distance_m": float(np.median(nearest)),
        "holdout_within_100m_train": int((nearest <= 100).sum()),
        "holdout_within_500m_train": int((nearest <= 500).sum()),
        "geojson_extent_west_south_east_north": extent,
        "splits": {name: {"buildings": len(ids), "tiles": len(set(tiles[ids])),
                          "damaged": int(y[ids].sum())}
                   for name, ids in (("train", train), ("test", test))},
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("split_manifest.csv"))
    args = parser.parse_args()
    evaluate(args.out, args.manifest)
