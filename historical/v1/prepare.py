"""Validate Florence tile pairs and extract features from xBD building footprints."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from shapely import box, contains_xy, from_wkt, get_coordinates
from shapely.geometry import Polygon

EVENT = "hurricane-florence"
SEED = 42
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
            if image.format != "PNG" or image.size != (1024, 1024) or image.mode != "RGB":
                raise ValueError(f"Unexpected image format: {name}")
            arrays.append(np.asarray(image, dtype=np.float32) / 255)
    return arrays


def read_annotations(data, tile, phase):
    stem = f"{tile}_{phase}_disaster"
    with (data / "labels" / f"{stem}.json").open() as stream:
        doc = json.load(stream)
    meta = doc["metadata"]
    if (meta["img_name"], meta["disaster"], meta["width"], meta["height"]) != (
        stem + ".png", EVENT, 1024, 1024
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


def image_channels(rgb):
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    gy, gx = np.gradient(gray)
    return gray, np.hypot(gx, gy)


def alignment(pre, post):
    """Score shared image structure at integer shifts spaced four pixels apart."""
    # Blur before subsampling. Compare the same interior region at every shift.
    a, b = [gaussian_filter(x, 2)[::4, ::4] for x in (pre, post)]
    a, b = [x - gaussian_filter(x, 3) for x in (a, b)]
    ref = a[4:-4:2, 4:-4:2].ravel()
    ref = ref - ref.mean()
    norm = np.linalg.norm(ref)
    scores = {}
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            window = b[4+dy:252+dy:2, 4+dx:252+dx:2].ravel()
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
        "alignment_status": status, "dx_px": dx * 4, "dy_px": dy * 4,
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
    values = []
    for rgb, (gray, gradient) in ((pre_rgb, pre), (post_rgb, post)):
        sampled_rgb = rgb[rows, cols]
        brightness = gray[rows, cols]
        edges = gradient[rows, cols]
        values.append(np.r_[sampled_rgb.mean(axis=0), brightness.mean(),
                            brightness.std(), edges.mean(), (edges > 0.08).mean()])
    before, after = values
    diff_gray = np.abs(post[0][rows, cols] - pre[0][rows, cols]).mean()
    diff_rgb = np.abs(post_rgb[rows, cols] - pre_rgb[rows, cols]).mean()
    return dict(zip(FEATURES, map(float, np.r_[before, after, after-before, diff_gray, diff_rgb])))


def prepare(data, out):
    out.mkdir(parents=True, exist_ok=True)
    sources = set()
    for folder, suffix in (("images", ".png"), ("labels", ".json")):
        for path in (data / folder).glob(f"{EVENT}_*{suffix}"):
            sources.add(path.stem.rsplit("_", 2)[0])
    if not sources:
        raise ValueError(f"No {EVENT} tiles under {data}")
    results, tiles = [], []
    totals = Counter()
    image_bounds = box(0, 0, 1024, 1024)
    for tile in sorted(sources):
        before_xy, before_geo = read_annotations(data, tile, "pre")
        after_xy, after_geo = read_annotations(data, tile, "post")
        if before_xy.keys() != after_xy.keys():
            raise ValueError(f"Pre/post building UID mismatch: {tile}")
        pre_rgb, post_rgb = load_images(data, tile)
        pre, post = image_channels(pre_rgb), image_channels(post_rgb)
        diagnostic = alignment(pre[0], post[0])
        tiles.append({"tile_id": tile, "buildings": len(after_xy), **diagnostic})
        totals[diagnostic["alignment_status"] + "_tiles"] += 1
        for uid, feature in after_xy.items():
            label = feature["properties"]["subtype"]
            totals[label] += 1
            if label == "un-classified":
                continue
            if diagnostic["alignment_status"] != "ok":
                totals["excluded_alignment"] += 1
                continue
            footprints = [polygon(index[uid]) for index in (before_xy, after_xy, before_geo, after_geo)]
            if any(shape is None for shape in footprints):
                totals["excluded_invalid_polygon"] += 1
                continue
            pre_xy, post_xy, pre_geo, post_geo = footprints
            if not all(geographic_bounds_valid(shape) for shape in (pre_geo, post_geo)):
                totals["excluded_geo_range"] += 1
                continue
            # A common pixel mask avoids comparing different parts of the footprint.
            if pre_xy.intersection(post_xy).area / pre_xy.union(post_xy).area < 0.95:
                totals["excluded_pixel_footprint_mismatch"] += 1
                continue
            if pre_geo.intersection(post_geo).area / pre_geo.union(post_geo).area < 0.95:
                totals["excluded_geo_footprint_mismatch"] += 1
                continue
            if not image_bounds.covers(pre_xy) or not image_bounds.covers(post_xy):
                totals["clipped_pixel_footprints"] += 1
            common = pre_xy.intersection(post_xy).intersection(image_bounds)
            if common.is_empty or common.area == 0:
                totals["excluded_small_mask"] += 1
                continue
            rows, cols = footprint_mask(common)
            if len(rows) < 5:
                totals["excluded_small_mask"] += 1
                continue
            results.append({
                "building_id": uid, "tile_id": tile, "source_label": label,
                "actual_damage": LABELS[label], "geographic_wkt": post_geo.wkt,
                **extract(pre_rgb, post_rgb, pre, post, rows, cols),
            })
    if not results or len({r["building_id"] for r in results}) != len(results):
        raise ValueError("Expected unique building IDs and at least one usable building")
    write_csv(out / "tile_quality.csv", tiles)
    totals["eligible_buildings"] = len(results)
    totals["tiles_checked"] = len(tiles)
    (out / "preparation_summary.json").write_text(json.dumps(totals, indent=2, sort_keys=True) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    write_csv(args.out / "eligible_buildings.csv", prepare(args.data, args.out))
