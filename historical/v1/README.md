# Building damage classification from xBD imagery

This project uses paired Hurricane Florence satellite images and existing xBD building footprints to classify annotated buildings as damaged or undamaged. Feature extraction, training, and evaluation run locally on a CPU. ArcGIS Pro is used to map the held-out predictions.

## Reproduce the run

Run these commands from the project directory. The reference run used Python 3.14.0 on arm64 macOS. The pinned requirements include transitive dependencies. Place the downloaded xBD folders at `data/train/images` and `data/train/labels`, or pass their common parent with `--data`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python prepare.py --data data/train --out outputs
MPLCONFIGDIR=.venv/matplotlib .venv/bin/python evaluate.py --out outputs --size 4000
```

Both scripts use the saved inputs and overwrite their output files on rerun. The deterministic seed is 42. The raw data and generated intermediate input to the evaluation script are ignored by Git.

## Dataset and quality checks

Florence had 319 paired tiles and 6,446 annotated buildings in this download. The source counts were 4,689 no damage, 132 minor damage, 1,245 major damage, 54 destroyed, and 326 unclassified. The binary target maps no damage to 0 and combines minor, major, and destroyed as 1. The 326 unclassified buildings were excluded.

The preparation script checks that both PNGs open as 1,024 × 1,024 RGB images and that JSON image names and dimensions agree. It matches building UIDs across dates and across pixel and geographic annotations. The run encountered no missing files or UID mismatches. It parses footprints as polygons, checks topology and coordinate ranges, and requires at least 0.95 intersection-over-union across dates in both coordinate spaces.

Annotation agreement alone cannot establish image alignment. A coarse registration screen compares shared high-pass brightness structure on a four-pixel translation grid over ±16 pixels in each direction. It flags tiles if peak correlation is below 0.20 or if a nonzero shift improves correlation by at least 0.05. It excluded 69 weak matches and 75 suspected shifts, removing 1,763 classified buildings. A further 107 buildings failed the pixel footprint overlap check. No remaining classified buildings failed topology, geographic overlap, coordinate range, or minimum mask size checks. Of the retained footprints, 72 needed clipping at the image boundary.

The screen retained 175 tile pairs and 4,250 eligible buildings, including 918 damaged. Manual overlays on tiles 00000028, 00000091, and 00000389 illustrated residual cloud in a passing tile, apparent displacement in a flagged tile, and heavy cloud and scene change in a weak match. The screen can exclude genuine scene change and can miss local shifts. The damaged share fell from 23.4% of the classified source labels to 21.6% of eligible observations.

## Features and split

For each building, the script intersects the two pixel footprints and clips the result to the image boundary. It samples the same pixel centres on both dates and requires at least five centres. Each date contributes seven features. These are mean red, green and blue, mean brightness, brightness standard deviation as a texture proxy, mean brightness-gradient magnitude, and the fraction of centres with gradient magnitude above 0.08 on the 0–1 brightness scale. The script adds seven signed post-minus-pre differences, mean absolute brightness change, and mean absolute RGB change, for 23 predictors in total. Gradients are calculated on the image before masking, so a gradient at a footprint edge can reflect neighbouring pixels.

Only these 23 image-derived features enter the estimators. The processed table retains UID, tile ID, source and binary labels, geographic WKT and split assignment for traceability.

The split starts with the eligible pool and groups by tile ID. The script also checks for building polygons on different tiles sharing at least 20% of the smaller footprint and would group any linked tiles together. The run detected zero such pairs. It scores 256 seeded group splits on closeness to 20% held out and to overall class prevalence, before any model fitting. It then samples within each partition to match that partition's class proportions and reach exactly 3,200 training and 800 test buildings. The split shares no tile IDs. Both splits contain both classes.

| Split | Tiles | Undamaged | Damaged | Total |
|---|---:|---:|---:|---:|
| Train | 136 | 2,509 | 691 | 3,200 |
| Test | 35 | 627 | 173 | 800 |

## Held-out evaluation

The Dummy classifier predicts the most frequent training class. Logistic Regression fits its standardisation inside a training-only pipeline. Logistic Regression and Random Forest use balanced class weights. The forest uses 200 trees, a minimum leaf size of five, and one CPU worker. There was no hyperparameter or threshold search. Precision, recall, and F1 describe the damaged class. Balanced accuracy averages the two class recalls.

| Model | Balanced accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Dummy | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.632 | 0.343 | 0.561 | 0.425 |
| Random Forest | 0.691 | 0.508 | 0.520 | 0.514 |

The Dummy classifier missed all 173 damaged buildings. Logistic Regression detected 97 damaged buildings with 186 false positives. The forest detected 90 with 87 false positives and missed 83 damaged buildings, including 78 of 165 major-damage examples. It missed all four minor-damage examples and one of four destroyed examples. Those two subtype samples are too small for reliable conclusions about performance by severity.

Held-out permutation importance measures the change in balanced accuracy after shuffling one feature at a time, repeated ten times. The forest relied most on change in mean gradient magnitude, post-disaster edge density and post-disaster mean gradient magnitude, with mean score drops of 0.057, 0.049 and 0.035. Related features can share or substitute for one another, so this ranking describes model reliance on this split.

## Limitations

- Tile grouping reduces same-image leakage, but this split still has spatial dependence. The nearest train–test building centroids were about 8 m apart, and 71 of 800 test centroids were within about 100 m of a training centroid. A spatial-block or buffered holdout would better test geographic generalisation.
- The evaluation covers screened imagery from one disaster. Cloud, illumination, imaging angle, landscape change and residual registration errors can influence the same features as damage. Screening also changes the population being evaluated.
- The binary target collapses a range of damage and relies on the provided footprints and labels. The workflow evaluates building classification only. Forest probability scores have received no calibration, so use them as model scores for inspection rather than operational risk estimates.

## Deliverables

| File | Contents |
|---|---|
| [prepare.py](prepare.py) and [evaluate.py](evaluate.py) | Quality checks, feature extraction, grouped sampling, model fitting, evaluation and export |
| [requirements.txt](requirements.txt) | Pinned environment |
| [building_features.csv](outputs/building_features.csv) | 4,000 building observations, 23 image features, labels, geographic WKT and split |
| [tile_quality.csv](outputs/tile_quality.csv), [preparation summary](outputs/preparation_summary.json) and [split summary](outputs/split_summary.json) | Quality and cohort diagnostics |
| [model metrics](outputs/model_metrics.csv) and [errors by source label](outputs/errors_by_source_label.csv) | Full-precision scores, confusion counts and class-specific errors |
| [Confusion matrices](outputs/confusion_matrices.png) and [permutation importance](outputs/forest_permutation_importance.png) | Evaluation figures |
| [Permutation importance CSV](outputs/forest_permutation_importance.csv) | Importance means and repeat standard deviations for all 23 features |
| [Held-out predictions](outputs/held_out_predictions.geojson) | 800 Random Forest predictions for mapping |

## ArcGIS Pro on UCL Citrix

1. Transfer `outputs/held_out_predictions.geojson` to a folder visible in your UCL Citrix Windows session. Keep the `.geojson` extension.
2. In ArcGIS Pro, open a map and search for **JSON To Features** in the Geoprocessing pane. Select the transferred file, set **Geometry Type** to **Polygon**, and save the output feature class to the project file geodatabase. [Esri tool documentation](https://pro.arcgis.com/en/pro-app/3.5/tool-reference/conversion/json-to-features.htm)
3. Open the output attribute table and confirm it has 800 features. Check the layer's spatial reference for WGS 1984, then zoom to the layer and inspect its position against the basemap.
4. Use **Unique Values** on `predicted_damage` to map predicted classes. Duplicate the layer and symbolise `actual_damage` to compare with reference labels. Apply a definition query of `correct = 0` to inspect errors. In the error layer, `predicted_damage` identifies false positives and false negatives. Use `damage_probability` for a graduated-colour score map.

The export uses the source xBD `lng_lat` polygons as WGS84 longitude/latitude in decimal degrees, as specified by RFC 7946. It does not apply a coordinate transformation. Export validation rereads every feature and checks polygon validity, geographic coordinate ranges, geometry equality with the source and feature identity. The observed extent was approximately 79.052°W to 77.861°W and 33.616°N to 34.893°N. The xBD annotation files have no explicit datum field, so the local checks verify coordinate order, range and plausible location rather than independently establishing the source datum. The import and basemap comparison in Citrix remain to be verified. [RFC 7946 coordinate reference system](https://www.rfc-editor.org/rfc/rfc7946.html#section-4)
