"""Map the finalized Florence predictions. Run in an open ArcGIS Pro project."""

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import arcpy


# UCL Desktop settings. With the two files together, the defaults work with runpy.
WORK_FOLDER = Path(__file__).resolve().parent
INPUT_GEOJSON = WORK_FOLDER / "held_out_predictions.geojson"
OUTPUT_FOLDER = WORK_FOLDER / "arcgis_runs"
CELL_METRES = 2000
MIN_BUILDINGS = 10
MIN_DAMAGED = 10
EXPORT_LAYOUTS = True
DETAIL_TILE = "hurricane-florence_00000451"  # A mixed-label tile for a readable close-up.

SOURCE_FIELDS = ("building_id", "tile_id", "source_label", "actual_damage", "predicted_damage",
                 "damage_probability", "correct", "error_type", "model")
EXPECTED = Counter(TN=481, FP=80, FN=74, TP=82)
EXPECTED_EXTENT = (-79.051749, 33.616015, -77.862319, 34.892473)
CLASS_CODES = {("undamaged", "undamaged"): "TN", ("undamaged", "damaged"): "FP",
               ("damaged", "undamaged"): "FN", ("damaged", "damaged"): "TP"}
OUTCOMES = {"TN": "True negative", "FP": "False positive",
            "FN": "False negative", "TP": "True positive"}

# ArcGIS RGB uses opacity from 0 to 100 as the fourth value.
DAMAGE_COLORS = {"undamaged": [49, 116, 158, 100], "damaged": [213, 94, 0, 100]}
OUTCOME_COLORS = {"True negative": [193, 201, 205, 100], "True positive": [20, 126, 112, 100],
                  "False positive": [229, 153, 32, 100], "False negative": [138, 65, 137, 100]}
GRID_COLORS = {"No observations": [255, 255, 255, 0], "Low support": [180, 185, 187, 100],
               "0%": [255, 255, 214, 100], ">0 to 10%": [254, 217, 142, 100],
               ">10 to 25%": [254, 153, 74, 100], ">25 to 50%": [222, 71, 37, 100],
               ">50%": [139, 19, 46, 100]}


def check_polygons(dataset, wkid, expected_count):
    desc = arcpy.Describe(dataset)
    count = int(arcpy.management.GetCount(dataset)[0])
    if (desc.shapeType != "Polygon" or desc.spatialReference.factoryCode != wkid
            or count != expected_count):
        raise ValueError(f"{dataset}: got {count} {desc.shapeType} features in "
                         f"{desc.spatialReference.name}. Expected {expected_count} polygons, WKID {wkid}.")
    return desc.extent


def import_buildings(gdb):
    """Check the geographic copy against the file before deriving a display category."""
    source = json.loads(INPUT_GEOJSON.read_text(encoding="utf-8"))
    features = source["features"]
    if source["type"] != "FeatureCollection" or any(f["geometry"]["type"] != "Polygon" for f in features):
        raise ValueError("Expected the finalized polygon FeatureCollection.")
    records = {f["properties"]["building_id"]: f["properties"] for f in features}
    if len(features) != sum(EXPECTED.values()) or len(records) != len(features):
        raise ValueError("Expected 717 unique buildings. Check that the input is the revised export.")

    geographic = str(gdb / "buildings_wgs84")
    arcpy.conversion.JSONToFeatures(str(INPUT_GEOJSON), geographic, "POLYGON")
    extent = check_polygons(geographic, 4326, len(records))
    bounds = (extent.XMin, extent.YMin, extent.XMax, extent.YMax)
    if any(abs(actual - expected) > 0.00001 for actual, expected in zip(bounds, EXPECTED_EXTENT)):
        raise ValueError(f"Unexpected longitude/latitude extent for the finalized file: {bounds}")
    missing = set(SOURCE_FIELDS) - {f.name.lower() for f in arcpy.ListFields(geographic)}
    if missing:
        raise ValueError(f"Fields missing after GeoJSON import: {sorted(missing)}")

    arcpy.management.AddField(geographic, "outcome", "TEXT", field_length=20)
    counts = Counter()
    seen = set()
    tiles = set()
    with arcpy.da.UpdateCursor(geographic, [*SOURCE_FIELDS, "outcome"]) as cursor:
        for row in cursor:
            uid, tile, label, actual, predicted, score, correct, error_type, model = row[:-1]
            original = records[uid]
            for field, value in zip(SOURCE_FIELDS, row[:-1]):
                if field == "damage_probability":
                    matches = value is not None and math.isclose(value, original[field], abs_tol=1e-7)
                else:
                    matches = value == original[field]
                if not matches:
                    raise ValueError(f"{uid}: imported {field} differs from the GeoJSON")
            code = CLASS_CODES[actual, predicted]
            if (uid in seen or not tile or model != "random_forest"
                    or label not in {"no-damage", "minor-damage", "major-damage", "destroyed"}
                    or (actual == "undamaged") != (label == "no-damage")
                    or code != error_type or correct != int(actual == predicted)
                    or not 0 <= score <= 1 or (score > 0.5) != (predicted == "damaged")):
                raise ValueError(f"{uid}: inconsistent building ID, label, score or outcome")
            seen.add(uid)
            tiles.add(tile)
            counts[code] += 1
            row[-1] = OUTCOMES[code]
            cursor.updateRow(row)
    if seen != records.keys() or len(tiles) != 35 or counts != EXPECTED:
        raise ValueError(f"Unexpected import: {len(seen)} IDs, {len(tiles)} tiles, outcomes {counts}")
    import_summary = (f"Imported {len(seen)} unique polygons, {len(tiles)} tiles, nine source fields. "
                      f"WKID 4326 extent (west, south, east, north): {bounds}.")
    return geographic, seen, import_summary


def grid_id(x, y):
    """Lower-left UTM coordinates. Exact grid-line points go east or north."""
    west = math.floor(x / CELL_METRES) * CELL_METRES
    south = math.floor(y / CELL_METRES) * CELL_METRES
    return f"E{west}_N{south}"


def cell_measures(counts):
    tn, fp, fn, tp = (counts[code] for code in ("TN", "FP", "FN", "TP"))
    n = tn + fp + fn + tp
    errors = fp + fn
    damaged = fn + tp
    error_pct = 100 * errors / n if n else None
    fn_pct = 100 * fn / damaged if damaged else None
    if n == 0:
        band = "No observations"
    elif n < MIN_BUILDINGS:
        band = "Low support"
    elif errors == 0:
        band = "0%"
    elif error_pct <= 10:
        band = ">0 to 10%"
    elif error_pct <= 25:
        band = ">10 to 25%"
    elif error_pct <= 50:
        band = ">25 to 50%"
    else:
        band = ">50%"
    return {"n_total": n, "n_errors": errors, "n_damaged": damaged,
            "n_tn": tn, "n_fp": fp, "n_fn": fn, "n_tp": tp,
            "error_pct": error_pct, "fn_pct": fn_pct, "low_err_n": int(n < MIN_BUILDINGS),
            "low_fn_n": int(damaged < MIN_DAMAGED), "error_band": band}


def analyse_grid(gdb, buildings, building_ids, utm):
    extent = check_polygons(buildings, utm.factoryCode, len(building_ids))
    west = math.floor(extent.XMin / CELL_METRES) * CELL_METRES
    south = math.floor(extent.YMin / CELL_METRES) * CELL_METRES
    cols = math.floor((extent.XMax - west) / CELL_METRES) + 1
    rows = math.floor((extent.YMax - south) / CELL_METRES) + 1
    grid = str(gdb / "error_grid")
    with arcpy.EnvManager(outputCoordinateSystem=utm):
        arcpy.management.CreateFishnet(grid, f"{west} {south}", f"{west} {south + CELL_METRES}",
                                      CELL_METRES, CELL_METRES, rows, cols,
                                      labels="NO_LABELS", geometry_type="POLYGON")
    check_polygons(grid, utm.factoryCode, rows * cols)

    # One representative point per projected polygon prevents double counting at grid edges.
    arcpy.management.AddField(buildings, "grid_id", "TEXT", field_length=32)
    by_cell = defaultdict(Counter)
    assigned = set()
    detail_boxes = []
    with arcpy.da.UpdateCursor(buildings, ["SHAPE@", "building_id", "tile_id", "error_type", "grid_id"]) as cursor:
        for row in cursor:
            polygon, uid, tile, code, _ = row
            if uid in assigned:
                raise ValueError(f"Duplicate projected building: {uid}")
            point = polygon.centroid  # ArcGIS uses an interior label point if the centroid lies outside.
            key = grid_id(point.X, point.Y)
            row[-1] = key
            cursor.updateRow(row)
            assigned.add(uid)
            by_cell[key][code] += 1
            if tile == DETAIL_TILE:
                detail_boxes.append(polygon.extent)
    if assigned != building_ids:
        raise ValueError("Projected building IDs differ from the geographic copy.")

    fields = [["grid_id", "TEXT", "Cell ID", 32]]
    fields += [[name, "LONG"] for name in ("n_total", "n_errors", "n_damaged", "n_tn", "n_fp", "n_fn", "n_tp")]
    fields += [["error_pct", "DOUBLE"], ["fn_pct", "DOUBLE"], ["low_err_n", "SHORT"],
               ["low_fn_n", "SHORT"], ["error_band", "TEXT", "Error-rate category", 24]]
    arcpy.management.AddFields(grid, fields)
    names = [field[0] for field in fields]
    with arcpy.da.UpdateCursor(grid, ["SHAPE@", *names]) as cursor:
        for row in cursor:
            centre = row[0].centroid
            key = grid_id(centre.X, centre.Y)
            values = cell_measures(by_cell.get(key, Counter()))
            row[1:] = [key] + [values[name] for name in names[1:]]
            cursor.updateRow(row)

    # Read the stored fields back, including NULL rates in cells with zero denominators.
    checked = set()
    totals = Counter()
    err_supported = fn_supported = 0
    with arcpy.da.SearchCursor(grid, names) as cursor:
        for row in cursor:
            key = row[0]
            values = dict(zip(names[1:], row[1:]))
            if key in checked or values != cell_measures(by_cell.get(key, Counter())):
                raise ValueError(f"Duplicate cell ID or incorrect stored grid statistics: {key}")
            checked.add(key)
            for code in EXPECTED:
                totals[code] += values["n_" + code.lower()]
            err_supported += values["low_err_n"] == 0
            fn_supported += values["low_fn_n"] == 0
    if by_cell.keys() - checked or totals != EXPECTED:
        raise ValueError(f"Grid did not conserve the building outcomes: {totals}")
    summary = [f"{CELL_METRES} m grid: {cols} columns x {rows} rows; {len(by_cell)} occupied cells.",
               f"Cells meeting the error denominator minimum ({MIN_BUILDINGS} buildings): {err_supported}.",
               f"Cells meeting the FN denominator minimum ({MIN_DAMAGED} damaged): {fn_supported}.",
               f"Assigned once: {len(assigned)} buildings; TN={totals['TN']}, FP={totals['FP']}, "
               f"FN={totals['FN']}, TP={totals['TP']}.",
               f"Overall error: {100 * (totals['FP'] + totals['FN']) / len(assigned):.2f}%. "
               f"False-negative rate: {100 * totals['FN'] / (totals['FN'] + totals['TP']):.2f}%."]
    detail = None
    if detail_boxes:
        detail = arcpy.Extent(min(e.XMin for e in detail_boxes), min(e.YMin for e in detail_boxes),
                              max(e.XMax for e in detail_boxes), max(e.YMax for e in detail_boxes),
                              spatial_reference=utm)
    return grid, detail, summary


def style_layer(layer, field, colors):
    sym = layer.symbology
    sym.updateRenderer("UniqueValueRenderer")
    sym.renderer.fields = [field]
    sym.renderer.useDefaultSymbol = False
    styled_values = set()
    for group in sym.renderer.groups:
        items = group.items
        for item in items:
            value = item.values[0][0]
            styled_values.add(value)
            color = colors[value]
            item.symbol.color = {"RGB": color}
            item.symbol.outlineColor = {"RGB": [63, 65, 68, 55 if color[3] else 0]}
            item.symbol.size = 0.35
            if value == "Low support":
                item.label = f"Low support (fewer than {MIN_BUILDINGS} buildings)"
        # Keep ArcGIS Pro's generated category order: assigning group.items can
        # fail in Pro 3.5.3. Reorder legend classes in the Symbology pane if needed.
    with arcpy.da.SearchCursor(layer, [field]) as cursor:
        if styled_values != {row[0] for row in cursor}:
            raise ValueError(f"The renderer did not include every category of {field}.")
    layer.symbology = sym


def add_maps(project, tag, buildings, grid, utm, detail):
    separate_maps = callable(getattr(project, "createMap", None))
    active = project.activeMap
    if not separate_maps and (active is None or active.mapType != "MAP"):
        raise RuntimeError("Open a 2D map view for the four review layers on this Pro version.")
    maps = {}
    for title, dataset, field, colors in [
        ("Reference damage", buildings, "actual_damage", DAMAGE_COLORS),
        ("Predicted damage", buildings, "predicted_damage", DAMAGE_COLORS),
        ("Classification outcomes", buildings, "outcome", OUTCOME_COLORS),
        ("Grid error rates", grid, "error_band", GRID_COLORS),
    ]:
        if separate_maps:
            review_map = project.createMap(f"{tag} - {title}", "MAP")
            # Remove only the defaults of this NEW map so the PDFs work offline.
            roots = [layer for layer in review_map.listLayers() if "\\" not in layer.longName]
            for layer in roots:
                review_map.removeLayer(layer)
            review_map.spatialReference = utm
        else:
            review_map = active
        layer = review_map.addDataFromPath(dataset)
        layer.name = title if separate_maps else f"{tag} - {title}"
        style_layer(layer, field, colors)
        if separate_maps:
            view_extent = detail if dataset == buildings and detail is not None else arcpy.Describe(dataset).extent
            review_map.defaultCamera.setExtent(view_extent)
        else:
            layer.visible = title == "Classification outcomes"
        maps[title] = review_map
    return maps, separate_maps


def rectangle(x, y, width, height):
    corners = [(x, y), (x, y + height), (x + width, y + height), (x + width, y), (x, y)]
    return arcpy.Polygon(arcpy.Array([arcpy.Point(*corner) for corner in corners]))


def export_layout(project, run_dir, title, panels, filename, note):
    layout = project.createLayout(29.7, 21.0, "CENTIMETER", f"{run_dir.name} - {title}")
    project.createTextElement(layout, arcpy.Point(0.8, 19.7), "POINT", title, 18)
    for x, (heading, review_map, extent) in zip((0.8, 15.2), panels):
        project.createTextElement(layout, arcpy.Point(x, 18.5), "POINT", heading, 12)
        frame = layout.createMapFrame(rectangle(x, 5.8, 13.7, 12.1), review_map, heading)
        frame.camera.setExtent(extent)
        frame.camera.scale *= 1.12
        legend = layout.createMapSurroundElement(rectangle(x, 2.1, 13.7, 3.4), "LEGEND", frame)
        legend.showTitle = False
        legend.fittingStrategy = "AdjustFontSize"
        legend.columnCount = 2
    project.createTextElement(layout, arcpy.Point(0.8, 1.3), "POINT", note, 9)
    project.createTextElement(layout, arcpy.Point(0.8, 0.6), "POINT",
                              "Source: xBD / xView2 (Gupta et al., 2019), Maxar imagery. "
                              "Adapted for this study. CC BY-NC-SA 4.0 "
                              "(https://creativecommons.org/licenses/by-nc-sa/4.0/).", 8)
    pdf = run_dir / filename
    if callable(getattr(arcpy.mp, "CreateExportFormat", None)) and callable(getattr(layout, "export", None)):
        pdf_format = arcpy.mp.CreateExportFormat("PDF", str(pdf))
        pdf_format.resolution = 200
        layout.export(pdf_format)
    else:
        layout.exportToPDF(str(pdf), resolution=200)
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise RuntimeError(f"No PDF produced at {pdf}")
    return pdf


def main():
    project = arcpy.mp.ArcGISProject("CURRENT")
    if project.isReadOnly or not project.filePath or not Path(project.filePath).is_file():
        raise RuntimeError("Open and save a writable ArcGIS Pro project before running this script.")
    if not INPUT_GEOJSON.is_file():
        raise FileNotFoundError(INPUT_GEOJSON)
    if any(not isinstance(value, int) or value < 1 for value in (CELL_METRES, MIN_BUILDINGS, MIN_DAMAGED)):
        raise ValueError("Grid width and minimum denominators must be positive integers.")

    run_dir = OUTPUT_FOLDER / datetime.now().strftime("Florence_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Working in {run_dir}")
    gdb = run_dir / "florence.gdb"
    utm = arcpy.SpatialReference(32617)
    # Use complete datasets even if the Python Window has an active display extent.
    with arcpy.EnvManager(overwriteOutput=False, addOutputsToMap=False, extent="MAXOF"):
        arcpy.management.CreateFileGDB(str(run_dir), gdb.name)
        geographic, ids, import_summary = import_buildings(gdb)
        buildings = str(gdb / "buildings_utm17")
        arcpy.management.Project(geographic, buildings, utm)
        issues = str(gdb / "geometry_issues")
        arcpy.management.CheckGeometry([geographic, buildings], issues, "ESRI")
        if int(arcpy.management.GetCount(issues)[0]):
            raise ValueError(f"Geometry problems found. Inspect {issues}.")
        arcpy.management.Delete(issues)
        grid, detail, summary = analyse_grid(gdb, buildings, ids, utm)

    maps, separate_maps = add_maps(project, run_dir.name, buildings, grid, utm, detail)
    project.save()
    summary[:0] = [f"ArcGIS Pro {arcpy.GetInstallInfo()['Version']}", f"Project: {project.filePath}",
                   f"Input: {INPUT_GEOJSON}", f"Geodatabase: {gdb}",
                   import_summary,
                   "WGS84 and UTM 17N polygon checks passed. Four review layers added."]
    if (EXPORT_LAYOUTS and separate_maps and detail is not None
            and callable(getattr(project, "createLayout", None)) and callable(getattr(project, "createTextElement", None))):
        overview = arcpy.Describe(grid).extent
        comparisons = [
            ("Hurricane Florence reference and predicted damage", "damage_comparison.pdf",
             [("Reference labels", maps["Reference damage"], detail),
              ("Random Forest predictions", maps["Predicted damage"], detail)],
             f"Previously observed holdout. Detail at {DETAIL_TILE}, same extent and scale."),
            ("Hurricane Florence classification errors", "spatial_errors.pdf",
             [("Study area: error rate", maps["Grid error rates"], overview),
              ("Example tile: outcomes", maps["Classification outcomes"], detail)],
             f"Left: {CELL_METRES} m cells; low support below {MIN_BUILDINGS} buildings. "
             f"Right: detail at {DETAIL_TILE}. The two scales differ."),
        ]
        for title, filename, panels, note in comparisons:
            try:
                pdf = export_layout(project, run_dir, title, panels, filename, note)
                summary.append(f"Exported: {pdf}")
            except Exception as exc:
                # A layout or PDF failure should leave the validated data and maps available.
                summary.append(f"Layout incomplete ({filename}): {type(exc).__name__}: {exc}")
        project.save()
    else:
        summary.append("Layouts skipped. Check EXPORT_LAYOUTS, the detail tile and Pro layout API support.")
    report = run_dir / "run_summary.txt"
    report.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"Run record: {report}")


if __name__ == "__main__":
    main()
