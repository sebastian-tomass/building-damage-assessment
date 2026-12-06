# Map Hurricane Florence building predictions in ArcGIS Pro

The input is the Random Forest prediction for each of 717 buildings in the previously observed Florence holdout. The script builds four thematic layers, calculates error rates on a 2 km grid, and creates two comparison PDFs when the installed ArcGIS Pro version supports layout creation. Run it in **UCL Desktop on Windows**, after the local machine-learning workflow.

**Completed run.** ArcGIS Pro 3.5.3 on UCL Desktop imported and projected all 717 polygons, created four layers, assigned every building once and exported both layouts. The recorded counts match the local GeoJSON and independent grid calculation. The published run record retains filenames and omits machine-specific directory paths. [Run summary](results/arcgis/run_summary.txt) · [Damage comparison](results/arcgis/damage_comparison_final.pdf) · [Spatial errors](results/arcgis/spatial_errors_final.pdf)

## 1. Transfer two files and save a project

Copy [arcgis_analysis.py](arcgis_analysis.py) and the revised [held_out_predictions.geojson](results/held_out_predictions.geojson) into **the same persistent folder** that you can read and write on UCL Desktop. Keep their filenames. The source imagery, model environment and version 1 archive can stay on your Mac.

Start ArcGIS Pro on UCL Desktop. On the start page choose the **Map** project template, name the project (for example, `FlorenceReview`), choose a persistent Windows location and confirm. Open the 2D map view and press **Ctrl+S**. The script adds maps or layers to this project and saves it. Use a separate project if you have an unrelated one open. [Esri project tutorial](https://pro.arcgis.com/en/pro-app/latest/get-started/create-a-project.htm)

## 2. Check the session and paths

On the **Analysis** tab, open the **Python** drop-down in the **Geoprocessing** group and choose **Python Window**. Run these lines in its prompt. [Esri Python Window](https://pro.arcgis.com/en/pro-app/3.6/arcpy/get-started/python-window.htm)

```python
import importlib.util
print(importlib.util.find_spec("arcpy"))
import arcpy
info = arcpy.GetInstallInfo()
print(info["ProductName"], info["Version"], info.get("LicenseLevel"))
project = arcpy.mp.ArcGISProject("CURRENT")
print(project.filePath, "read-only =", project.isReadOnly)
print(project.activeMap.name if project.activeMap else "Open a 2D map view")
del project  # Release this diagnostic reference before the script opens CURRENT.
```

Expect an ArcPy module, the installed ArcGIS Pro version, your saved `.aprx` path and `read-only = False`. Use the environment supplied with ArcGIS Pro. The workflow uses core tools with file-geodatabase inputs and needs no additional extension. [Installation information](https://pro.arcgis.com/en/pro-app/latest/arcpy/functions/getinstallinfo.htm) · [Current project and save behaviour](https://pro.arcgis.com/en/pro-app/3.3/arcpy/mapping/arcgisproject-class.htm)

Replace the example Windows path below with your **actual** Citrix path. The default input is next to the script and the default output folder is `arcgis_runs` beside it. For other locations, edit `INPUT_GEOJSON` and `OUTPUT_FOLDER` together at the top of the script. Use Windows raw strings such as `Path(r"U:\FlorenceGIS\held_out_predictions.geojson")`. Keep the grid and support settings at their defaults to reproduce this guide.

```python
from pathlib import Path
import hashlib
import runpy
import tempfile

script = Path(r"U:\FlorenceGIS\arcgis_analysis.py")
print(script.is_file())
settings = runpy.run_path(str(script))  # Loads settings without calling main().
source = settings["INPUT_GEOJSON"]
output = settings["OUTPUT_FOLDER"]
print(source, source.is_file())
print(hashlib.sha256(source.read_bytes()).hexdigest())
output.mkdir(parents=True, exist_ok=True)
probe = tempfile.NamedTemporaryFile(dir=output)
probe.write(b"write test")
probe.close()
print("Output write test passed:", output)
```

Both file checks should be `True`. The supplied GeoJSON has SHA-256 `6a986d583c75b78d1b74f388538bfd3b1c1cf279ebe1bfef13d2f66ac6a5e099`. A different digest means the bytes differ. The script also checks the contents, so reformatting the same JSON alone does not invalidate the analysis.

## 3. Run the workflow

In the same Python Window, run this line. It also works after editing and saving the settings.

```python
_ = runpy.run_path(str(script), run_name="__main__")
```

The script prints its run folder first. Each execution uses a dated folder such as `arcgis_runs/Florence_YYYYMMDD_HHMMSS/`. Keep that folder in place because the project layers reference its geodatabase. On completion, read `run_summary.txt` for the version, paths, reconciled counts and status of each PDF.

| Expected output | Use |
|---|---|
| `florence.gdb/buildings_wgs84` | Geographic import with source fields and a descriptive `outcome` field |
| `florence.gdb/buildings_utm17` | Building polygons in metres, including one `grid_id` per building |
| `florence.gdb/error_grid` | Complete fishnet with cell counts, rates, support flags and map categories |
| Four project layers | Reference damage, predicted damage, classification outcomes and grid error rates |
| `damage_comparison.pdf` | Reference and predicted labels side by side at the same scale |
| `spatial_errors.pdf` | Regional error-rate grid alongside building outcomes at a closer scale |
| `run_summary.txt` | Run record with version, file locations, validation counts and export status |

On versions with map creation support, open **Catalog → Project → Maps** and **Layouts**. Items are prefixed with the run name. Each map has one thematic layer. The three building maps open around example tile `hurricane-florence_00000451`, chosen because its 14 buildings illustrate all four outcomes. All 717 buildings remain in each layer. Use **Zoom To Layer** to see the full region. Newly created maps use a plain background so they can be rendered offline.

**Recreate the published layouts.** The script writes the filenames above. The reviewed exports in `results/arcgis/` have the suffix `_final.pdf`. For the spatial error layout, open the classification outcomes map, choose **Map → Basemap** and add imagery beneath the footprints. Keep the credits visible and export the layout again. The basemap provides visual context and may show a different acquisition date from the xBD image pair. The model inputs come from xBD.

Esri documents programmatic layout, map-frame and text creation in **Pro 3.2**. The script checks for those methods. With older map APIs it adds the four layers to the active 2D map and initially displays the outcomes layer. Toggle the other layers in **Contents**. For PDF export it uses `Layout.export` with a PDF format object where available (3.4 onward), otherwise `exportToPDF`. Set `EXPORT_LAYOUTS = False` to run only the data and map stages. A layout failure is recorded separately after the maps have been saved. [Pro 3.2 additions](https://pro.arcgis.com/en/pro-app/3.2/get-started/whats-new-in-arcgis-pro.htm) · [Layout and legacy PDF methods](https://pro.arcgis.com/en/pro-app/3.3/arcpy/mapping/layout-class.htm) · [Pro 3.4 export formats](https://pro.arcgis.com/en/pro-app/3.4/arcpy/mapping/createexportformat.htm)

## 4. What the spatial analysis does

**Import and check the observations.** `import_buildings` uses **JSON To Features** with polygon geometry and a new file geodatabase. It checks the feature count, geographic extent, spatial reference, UIDs and all nine source attributes. It derives `outcome` from `actual_damage` and `predicted_damage` with damaged as the positive class, then checks agreement with the supplied `error_type` and `correct`. For example, an actually damaged building predicted as undamaged becomes **False negative**. `damage_probability` is an uncalibrated forest score. [JSON To Features](https://pro.arcgis.com/en/pro-app/3.3/tool-reference/conversion/json-to-features.htm) · [Create File Geodatabase](https://pro.arcgis.com/en/pro-app/3.3/tool-reference/data-management/create-file-gdb.htm)

**Project before measuring.** The GeoJSON stores longitude and latitude in degrees and is interpreted as WGS84. **Project** creates a second copy in **WGS 1984 UTM Zone 17N, EPSG 32617**, so a grid side can be specified in metres. The extent is centred in zone 17 and reaches about 0.14° east of its nominal 78°W boundary. One continuous local projection suits these kilometre-scale summaries. Both systems use WGS84. **Check Geometry** checks both polygon copies and retains an issues table if problems occur. The CRS and extent checks verify the exported coordinate convention. They cannot independently establish the datum of the original xBD annotations. [Project](https://pro.arcgis.com/en/pro-app/3.3/tool-reference/data-management/project.htm) · [Check Geometry and licence coverage](https://pro.arcgis.com/en/pro-app/3.3/tool-reference/data-management/check-geometry.htm)

**Build the grid and count each UID once.** `analyse_grid` uses **Create Fishnet** to make north-up 2,000 m squares, aligned to whole 2,000 m multiples of UTM easting and northing. An ID such as `E774000_N3846000` identifies the southwest corner. A roof can overlap two squares. Its projected centroid determines one square, and ArcGIS supplies a label point if the true centroid falls outside the polygon. Rounding the coordinates down to grid multiples implements a half-open boundary rule. A point exactly on a shared edge goes to the eastern or northern square. The script verifies unique assignments, reads back the stored cell statistics and reconciles the four outcome totals. [Create Fishnet](https://pro.arcgis.com/en/pro-app/3.3/tool-reference/data-management/create-fishnet.htm) · [ArcPy polygon centroid](https://pro.arcgis.com/en/pro-app/3.3/arcpy/classes/polygon.htm)

| Cell field | Calculation and interpretation |
|---|---|
| `n_tn`, `n_fp`, `n_fn`, `n_tp` | Counts of the four mutually exclusive outcomes |
| `n_total`, `n_errors`, `n_damaged` | All buildings, FP + FN, and TP + FN respectively |
| `error_pct` | 100 × (FP + FN) / all buildings. NULL in an empty cell. |
| `fn_pct` | 100 × FN / actually damaged buildings. NULL when no building was actually damaged. |
| `low_err_n`, `low_fn_n` | 1 when the relevant denominator is below 10, including zero. Otherwise 0. |
| `error_band` | Map category for the overall error percentage, with separate classes for empty and low-support cells |

The 2 km choice gives 33 occupied cells, of which 19 contain at least 10 buildings. A smaller grid fragments an already clustered sample. Ten is a descriptive display threshold. Spatial dependence and small denominators still affect interpretation. Rates with positive but small denominators remain in the table. To inspect missed damage spatially, duplicate the grid layer, apply `low_fn_n = 0` and symbolise `fn_pct` using **Graduated Colors**. Only four cells meet that criterion in the reference calculation.

**Make comparable maps.** `style_layer` uses the same blue for undamaged and orange for damaged on both classification layers. The outcome layer uses grey for true negatives, teal for true positives, amber for false alerts and purple for missed damage. The grid uses progressively darker warm colours for higher error, a distinct grey for low support and transparent fill for no observations. Supported zero-error cells have a pale fill. The grid covers the bounding rectangle of the holdout, including gaps with no sampled buildings. Its colours describe model errors in observed buildings. Changing grid size or origin can change the pattern. [Unique-value renderer](https://pro.arcgis.com/en/pro-app/3.3/arcpy/mapping/uniquevaluerenderer-class.htm) · [Polygon symbol colours and outlines](https://pro.arcgis.com/en/pro-app/3.3/arcpy/mapping/symbol-class.htm)

## 5. Acceptance checks in UCL Desktop

1. **Import and placement.** Open both building tables. Expect 717 unique UIDs across 35 tiles in each. Check **Layer Properties → Source** for polygon geometry, WKID **4326** on the geographic copy and **32617** on the projected copy and fishnet. The geographic extent should be about 79.052°W–77.862°W and 33.616°N–34.892°N. For a visual location check, add a basemap to a map and zoom to a group of buildings.
2. **Confusion counts.** Use **Select By Attributes** on the outcome layer. Expect 481 true negatives, 80 false positives, 74 false negatives and 82 true positives. `correct = 0` should select 154 rows. Clear the selection between checks. The two binary layers should contain 156 reference-damaged and 162 predicted-damaged buildings.
3. **Grid conservation.** With default settings expect **54 columns × 73 rows = 3,942 polygons**, 33 with `n_total > 0` and 14 with `0 < n_total < 10`. In the table use `n_total > 0 AND n_total < 10` for the latter selection. Across all cells the count sums should be 717 total, 154 errors, 156 actually damaged and 74 false negatives. Dividing summed counts gives **21.48% overall error** and **47.44% false-negative rate**. Averaging cell percentages gives a different weighting.
4. **Denominators and flags.** Inspect `E774000_N3846000`. The independent reference gives 75 buildings, seven errors and one actually damaged building, which was missed. Expect `error_pct ≈ 9.33`, `fn_pct = 100`, `low_err_n = 0` and `low_fn_n = 1`. In `E774000_N3848000`, 109 buildings include zero actually damaged buildings, so `fn_pct` should be NULL. An empty cell should have zero counts, NULL for both percentages and both low-support flags set.
5. **Inspect the cartography.** Check the shared colours and equal extents of the binary comparison. In the second layout the grid intentionally shows a wider area than the outcome panel. Inspect both PDFs at normal reading size for legible symbols, complete legends, credits and cropped text. Adjust the frame extents or legend spacing in Layout view, add a metric scale bar if desired, retain any basemap attribution, and save or export the finished layout. The example tile illustrates classification outcomes. Study-wide performance comes from the full held-out table.

## 6. Verification and troubleshooting

**Executed on macOS.** An independent read with R's `sf` found 717 valid WGS84 polygons. GDAL 3.8.5 and PROJ 9.5.1 supplied the independent projection for the acceptance counts above. All 717 true centroids fell within their polygons, and ten projected polygon envelopes crossed a grid line. The script's two plain-Python cell functions reproduced the independently calculated assignments and rates. Separate checks covered exact grid boundaries, zero denominators, low support and the percentage band cutoffs.

**Executed on UCL Desktop.** The ArcGIS Pro 3.5.3 run recorded 481 true negatives, 80 false positives, 74 false negatives and 82 true positives. The 33 occupied cells included 19 meeting the overall error threshold and four meeting the false-negative denominator threshold. Both final PDFs were rendered and inspected separately. The script keeps the category order supplied by ArcGIS Pro because assigning `group.items` can fail in 3.5.3. To adjust the order, use the layer's **Symbology** pane. [Run summary](results/arcgis/run_summary.txt)

**Compatibility checks.** The script was parsed and compiled locally. The alternative map and PDF export paths for other Pro versions were checked against the Esri documentation above. The recorded execution covers version 3.5.3.

| Symptom | What to check |
|---|---|
| `arcpy` cannot import, or `CURRENT` fails | Open the Python Window inside the saved ArcGIS Pro project and repeat the session checks. |
| Input missing or the script reports 800 buildings | Use the revised 717-building file from `results/`. Check the filename, checksum and Windows path visible in Citrix. |
| Output cannot be created or is locked | Repeat the write probe in a persistent UCL folder. Close an open PDF or a process holding a geodatabase lock. A rerun creates a fresh run folder. |
| Count, field, CRS or geometry check stops the run | Check the input version and file integrity. Inspect the reported extent or the retained `geometry_issues` table. Resolve the source of the mismatch before accepting the map. |
| No new map view appeared | Open the run-prefixed maps in the Catalog pane. With the older-API fallback, find the layers in the active 2D map and toggle them. To find the geodatabase, add a folder connection to the run folder if necessary. |
| A layout was skipped or one PDF failed | Read its status in the summary. Check `EXPORT_LAYOUTS`, `DETAIL_TILE` and the installed version. The saved thematic layers can be placed manually using **Insert → New Layout → Map Frame** and **Share → Export Layout**. |
| Grid looks blank or a rate seems extreme | Zoom to an occupied cluster and inspect both denominators. Empty cells are transparent. A single missed positive can produce a 100% FN rate. |
