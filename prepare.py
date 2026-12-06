"""Validate Florence tile pairs and extract features from xBD building footprints."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from shapely import contains_xy, from_wkt, get_coordinates
from shapely.geometry import Polygon

EVENT = "hurricane-florence"
SEED = 42
TILE_SIZE = 1024
EDGE_TOLERANCE = 0.001  # Pixel units allow for small annotation rounding errors.
LABELS = {"no-damage": 0, "minor-damage": 1, "major-damage": 1, "destroyed": 1}
PER_DATE = ("red_mean", "green_mean", "blue_mean", "brightness_mean",
            "brightness_sd", "gradient_mean", "edge_density")
FEATURES = (
    [f"{phase}_{name}" for phase in ("pre", "post", "delta") for name in PER_DATE]
    + ["mean_absolute_brightness_change", "mean_absolute_rgb_change"]
)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_images(data, tile):
    arrays = []
    for phase in ("pre", "post"):
        name = f"{tile}_{phase}_disaster.png"
        with Image.open(data / "images" / name) as image:
            if image.format != "PNG" or image.size != (TILE_SIZE, TILE_SIZE) or image.mode != "RGB":
                raise ValueError(f"Unexpected image format: {name}")
            arrays.append(np.asarray(image, dtype=np.float32) / 255)
    return arrays


def read_annotations(data, tile, phase):
    stem = f"{tile}_{phase}_disaster"
    with (data / "labels" / f"{stem}.json").open() as stream:
        doc = json.load(stream)
    meta = doc["metadata"]
    if (meta["img_name"], meta["disaster"], meta["width"], meta["height"]) != (
        stem + ".png", EVENT, TILE_SIZE, TILE_SIZE
    ):
        raise ValueError(f"Image metadata mismatch: {stem}")
    pairs = {}
    for coordinate_space in ("xy", "lng_lat"):
        features = doc["features"][coordinate_space]
        indexed = {f["properties"]["uid"]: f for f in features}
        if len(indexed) != len(features):
            raise ValueError(f"Duplicate building IDs: {stem}")
        pairs[coordinate_space] = indexed
    xy, geographic = pairs["xy"], pairs["lng_lat"]
    if xy.keys() != geographic.keys():
        raise ValueError(f"Pixel/geographic UID mismatch: {stem}")
    for uid in xy:
        if xy[uid]["properties"].get("subtype") != geographic[uid]["properties"].get("subtype"):
            raise ValueError(f"Pixel/geographic label mismatch: {stem}, {uid}")
    return xy, geographic


def polygon(feature):
    shape = from_wkt(feature["wkt"], on_invalid="ignore")
    if isinstance(shape, Polygon) and shape.is_valid and shape.area > 0:
        return shape
    return None


def geographic_bounds_valid(shape):
    coords = get_coordinates(shape)
    return bool(np.isfinite(coords).all() and
                (np.abs(coords) <= [180, 90]).all())


def is_complete_interior(shape):
    """A polygon touching any chip edge may be one fragment of a building."""
    left, top, right, bottom = shape.bounds
    return (min(left, top) > EDGE_TOLERANCE
            and max(right, bottom) < TILE_SIZE - EDGE_TOLERANCE)


def image_channels(rgb):
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    gy, gx = np.gradient(gray)
    return gray, np.hypot(gx, gy)


def alignment(pre, post):
    """Screen for a tile-wide shift on a coarse grid. Images are never warped."""
    step = 4   # One downsampled cell represents four source pixels.
    margin = 4  # Search four cells either side of zero, i.e. ±16 source pixels.
    a, b = [gaussian_filter(x, 2)[::step, ::step] for x in (pre, post)]
    a, b = [x - gaussian_filter(x, 3) for x in (a, b)]
    y_end, x_end = a.shape[0] - margin, a.shape[1] - margin

    # Compare the same interior pre-event pixels at every candidate displacement.
    ref = a[margin:y_end:2, margin:x_end:2].ravel()
    ref = ref - ref.mean()
    norm = np.linalg.norm(ref)
    scores = {}
    for dy in range(-margin, margin + 1):
        for dx in range(-margin, margin + 1):
            window = b[margin+dy:y_end+dy:2, margin+dx:x_end+dx:2].ravel()
            window = window - window.mean()
            denominator = norm * np.linalg.norm(window)
            scores[dx, dy] = float(ref @ window / denominator) if denominator else 0.0
    dx, dy = max(scores, key=scores.get)
    zero, peak = scores[0, 0], scores[dx, dy]
    status = "ok"
    if peak < 0.20:
        status = "weak_match"
    elif (dx or dy) and peak - zero >= 0.05:
        status = "shift_suspected"
    return {
        "alignment_status": status, "dx_px": dx * step, "dy_px": dy * step,
        "zero_shift_correlation": zero, "best_correlation": peak,
    }


def footprint_mask(shape):
    xmin, ymin, xmax, ymax = shape.bounds
    xs = np.arange(int(np.floor(xmin)), int(np.ceil(xmax)))
    ys = np.arange(int(np.floor(ymin)), int(np.ceil(ymax)))
    inside = contains_xy(shape, xs[None, :] + 0.5, ys[:, None] + 0.5)
    rows, cols = np.nonzero(inside)
    return ys[rows], xs[cols]


def extract(pre_rgb, post_rgb, pre, post, rows, cols):
    """Summarise both dates over the same pixel centres and take post minus pre."""
    features = {}
    for phase, rgb, (gray, gradient) in (
        ("pre", pre_rgb, pre), ("post", post_rgb, post)
    ):
        # Accumulate RGB channels in double precision, especially on large roofs.
        red, green, blue = rgb[rows, cols].mean(axis=0, dtype=np.float64)
        brightness = gray[rows, cols]
        edges = gradient[rows, cols]
        values = (red, green, blue, brightness.mean(), brightness.std(),
                  edges.mean(), (edges > 0.08).mean())
        for name, value in zip(PER_DATE, values, strict=True):
            features[f"{phase}_{name}"] = float(value)
    for name in PER_DATE:
        features[f"delta_{name}"] = features[f"post_{name}"] - features[f"pre_{name}"]
    features["mean_absolute_brightness_change"] = float(
        np.abs(post[0][rows, cols] - pre[0][rows, cols]).mean())
    features["mean_absolute_rgb_change"] = float(
        np.abs(post_rgb[rows, cols] - pre_rgb[rows, cols]).mean())
    return features


def check_footprints(before_xy, after_xy, before_geo, after_geo):
    """Return the common pixel indices and post-event location, or one exclusion reason."""
    shapes = [polygon(f) for f in (before_xy, after_xy, before_geo, after_geo)]
    if any(shape is None for shape in shapes):
        return None, "invalid_polygon"
    pre_xy, post_xy, pre_geo, post_geo = shapes
    if not (geographic_bounds_valid(pre_geo) and geographic_bounds_valid(post_geo)):
        return None, "geo_range"

    common = pre_xy.intersection(post_xy)
    if common.area / pre_xy.union(post_xy).area < 0.95:
        return None, "pixel_footprint_mismatch"
    if pre_geo.intersection(post_geo).area / pre_geo.union(post_geo).area < 0.95:
        return None, "geo_footprint_mismatch"
    # Check each original outline. Their intersection could hide a boundary contact.
    if not (is_complete_interior(pre_xy) and is_complete_interior(post_xy)):
        return None, "tile_boundary"
    rows, cols = footprint_mask(common)
    if len(rows) < 5:
        return None, "small_mask"
    return (rows, cols, post_geo.wkt), "eligible"


def prepare(data, out):
    out.mkdir(parents=True, exist_ok=True)
    sources = set()
    for folder, suffix in (("images", ".png"), ("labels", ".json")):
        for path in (data / folder).glob(f"{EVENT}_*{suffix}"):
            sources.add(path.stem.rsplit("_", 2)[0])
    if not sources:
        raise ValueError(f"No {EVENT} tiles under {data}")

    results, tiles = [], []
    raw_labels = Counter()
    status_labels = {}
    outcome_labels = {}
    observed_ids = set()
    for tile in sorted(sources):
        before_xy, before_geo = read_annotations(data, tile, "pre")
        after_xy, after_geo = read_annotations(data, tile, "post")
        if before_xy.keys() != after_xy.keys():
            raise ValueError(f"Pre/post building UID mismatch: {tile}")
        if observed_ids.intersection(after_xy):
            raise ValueError(f"Duplicate building ID across tiles: {tile}")
        observed_ids.update(after_xy)
        pre_rgb, post_rgb = load_images(data, tile)
        pre, post = image_channels(pre_rgb), image_channels(post_rgb)
        diagnostic = alignment(pre[0], post[0])
        status = diagnostic["alignment_status"]
        labels = Counter(f["properties"]["subtype"] for f in after_xy.values())
        raw_labels.update(labels)
        status_labels.setdefault(status, Counter()).update(labels)
        tile_outcomes = Counter()
        for uid, feature in after_xy.items():
            label = feature["properties"]["subtype"]
            if label == "un-classified":
                reason = "unclassified"
            elif label not in LABELS:
                raise ValueError(f"Unknown damage label {label!r} in {tile}")
            elif status != "ok":
                reason = "alignment"
            else:
                mask, reason = check_footprints(
                    before_xy[uid], feature, before_geo[uid], after_geo[uid])
                if mask is not None:
                    rows, cols, geographic_wkt = mask
                    results.append({
                        "building_id": uid, "tile_id": tile, "source_label": label,
                        "actual_damage": LABELS[label], "geographic_wkt": geographic_wkt,
                        **extract(pre_rgb, post_rgb, pre, post, rows, cols),
                    })
            tile_outcomes[reason] += 1
            outcome_labels.setdefault(reason, Counter())[label] += 1
        tiles.append({
            "tile_id": tile, "buildings": len(after_xy), **diagnostic,
            **{name: labels[name] for name in (*LABELS, "un-classified")},
            "classified": len(after_xy) - labels["un-classified"],
            "eligible": tile_outcomes["eligible"],
            "excluded_boundary": tile_outcomes["tile_boundary"],
        })

    if not results:
        raise ValueError("No eligible buildings")
    summary = {
        "tiles_checked": len(tiles),
        "tiles_by_alignment_status": Counter(tile["alignment_status"] for tile in tiles),
        "raw_labels": raw_labels,
        "labels_by_alignment_status": status_labels,
        "labels_by_preparation_outcome": outcome_labels,
        "eligible_buildings": len(results),
        "eligible_tiles": len({r["tile_id"] for r in results}),
    }
    (out / "preparation_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_csv(out / "tile_quality.csv", tiles)
    write_csv(out / "eligible_buildings.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    prepare(args.data, args.out)
