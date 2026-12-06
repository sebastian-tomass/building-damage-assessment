# Building damage after Hurricane Florence

Can simple measurements of a building’s colour, brightness and texture in paired satellite images distinguish damaged from undamaged buildings? This project uses existing xBD footprints and scikit-learn to investigate that question across 169 image tiles. The Random Forest achieved **0.697 mean balanced accuracy** in five-fold validation by tile. With approximately 500 m between validation buildings and the nearest retained training building, its mean balanced accuracy fell to **0.663**.

**ArcGIS Pro 3.5.3** mapped 717 held-out building predictions across 35 tiles. The left panel shows the error rate in each occupied 2 km grid cell. The right panel shows individual outcomes on one example tile. Purple marks four missed cases of damage and amber marks one false alert. [Compare reference and predicted damage (PDF)](results/arcgis/damage_comparison_final.pdf) · [Spatial errors (PDF)](results/arcgis/spatial_errors_final.pdf)

[![Hurricane Florence error rates by grid cell and building outcomes over an aerial basemap](results/arcgis/spatial_errors_preview.png)](results/arcgis/spatial_errors_final.pdf)

## Data and screening

The project uses the Hurricane Florence subset of the xBD challenge training download. Each of its 319 tiles has a pre-event and a post-event RGB PNG (1,024 × 1,024 pixels), plus a JSON annotation file per date containing pixel and longitude/latitude polygons. We match images to annotation metadata and join polygons by building UID across dates and coordinate systems. The post-event reference label maps `no-damage` to **undamaged** and `minor-damage`, `major-damage` and `destroyed` to **damaged**. Of the 6,446 annotated observations, 326 are unclassified and excluded. The target-mask PNGs are unnecessary for this footprint-based task. [xBD dataset](https://xview2.org/dataset) · [Gupta et al., 2019](https://arxiv.org/abs/1911.09296)

A tile-wide alignment check compares local brightness structure at translations up to 16 pixels in each direction, in steps of four pixels. A best correlation below 0.20 is a **weak match**. At a peak of at least 0.20, a nonzero translation with a gain of at least 0.05 over zero displacement is a **suspected shift**. Both are excluded. Images are sampled at their supplied positions.

| Screen outcome | Tile pairs | Undamaged | Damaged | Damaged share of classified buildings |
|---|---:|---:|---:|---:|
| Passed | 175 | 3,413 | 944 | 21.7% |
| Suspected shift | 75 | 1,261 | 93 | 6.9% |
| Weak match | 69 | 15 | 394 | 96.3% |

Screening removed 34.0% of classified damaged buildings and 27.2% of undamaged buildings. The weak-match tiles contained 394 damaged buildings among 409 classified observations. Flooding, clouds and displacement can all reduce similarity. The screen changes the population being evaluated, and local offsets can remain in passing tiles. [Tile diagnostics](results/tile_quality.csv) · [Exclusions by label](results/preparation_summary.json)

## From footprints to observations

1. **Check the four polygons per UID.** Require valid positive-area polygons, plausible geographic coordinates and at least 0.95 pre/post intersection-over-union in each coordinate system. In the passing imagery, 107 classified buildings failed the pixel overlap check.
2. **Keep complete interior buildings.** The audit found roofs split between adjacent tiles under different UIDs. Exclude any building whose pre- **or** post-event outline touches or crosses a tile edge, allowing 0.001 pixel for rounding. This removes 391 of 4,250 otherwise eligible observations, leaving 3,859. All 31 candidate pairs identified in the audit, including 12 across the original partition, were eliminated. The exclusion also reduces coverage of large roofs that cross a chip boundary. [Historical audit with stitched roof examples](TECHNICAL_AUDIT.html)
3. **Sample a common footprint.** Select pixel centres strictly inside the intersection of the two outlines, with at least five centres required. The seven statistics on each date are mean red, green, blue and weighted brightness, brightness standard deviation, mean brightness-gradient magnitude, and the fraction of centres with gradient magnitude above 0.08. Add seven post-minus-pre differences and two mean absolute pixelwise changes (brightness and RGB), for **23 predictors**. Compute gradients before masking. Neighbouring pixels can therefore influence edges. Double-precision channel means reduce rounding error on large roofs. IDs, labels, tile membership and coordinates are excluded from the predictor list. [Preparation code](prepare.py) · [Feature dictionary](LEARNING_GUIDE.md#4-summarise-each-building)
4. **Preserve the original partition.** Intersect the eligible UIDs with the 4,000 previously sampled UIDs and keep each survivor on its original side. This excludes 365 original cohort members and leaves 224 eligible, previously unsampled buildings outside the model cohort. No new draw or search for a favourable split is needed. A spatial check found zero remaining cross-tile footprint pairs within approximately one metre among the 3,635 model observations. [Fixed split manifest](split_manifest.csv) · [Processed feature table and fold assignments](results/building_features.csv)

| Revised partition | Tiles | Undamaged | Damaged | Buildings |
|---|---:|---:|---:|---:|
| Training | 134 | 2,294 | 624 | 2,918 |
| Previously observed test | 35 | 561 | 156 | 717 |

## Model evaluation

**Five-fold validation on the 2,918 training observations is the main comparison.** The folds keep each image tile together and aim for similar class proportions. All models use the same folds. Logistic Regression fits a standard scaler within its training pipeline. Logistic Regression and Random Forest use balanced class weights on their fitting data. The forest uses 200 trees, at least five observations per leaf and one CPU worker. We kept the original model settings, default class decisions and seed 42.

| Model | Balanced accuracy, mean ± SD | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority Dummy | 0.500 ± 0.000 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.666 ± 0.017 | 0.357 | 0.659 | 0.461 |
| Random Forest | **0.697 ± 0.026** | **0.468** | 0.574 | **0.511** |
| Random Forest with 500 m buffer | 0.663 ± 0.032 | 0.431 | 0.508 | 0.464 |

Precision, recall and F1 refer to damaged buildings. Balanced accuracy averages recall in the two classes. Each fold contributes equally to the mean, and SD describes variation across the five folds. The Dummy model has zero predicted positives and its precision is recorded as zero. Logistic Regression detected a larger share of damaged buildings. The forest raised fewer false alerts and had the highest mean F1. Its training-derived impurity importance ranked post-event mean gradient, change in mean gradient and post-event edge density highest. These correlated features describe contrast and texture, and can reflect acquisition conditions as well as damage. [Fold scores and support](results/cv_folds.csv) · [Means and SDs for all metrics](results/cv_summary.csv) · [Forest importance](results/forest_importance.csv)

**Spatial sensitivity.** For the forest only, retain the same validation folds and remove fold-training buildings with a centroid within 500 m of a validation centroid. Distances use a local planar approximation at 34°N. This removed 273–480 training buildings per fold and reduced mean balanced accuracy by 0.034. Both geographic separation and the size and composition of the fitting sample changed.

**Previously observed test partition.** Each model was refitted on the full retained training set. These 717 observations are an interior subset of the test set already examined in version 1. Their scores describe the mapped predictions and provide a historical comparison.

| Model | Balanced accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority Dummy | 0.500 | 0.000 | 0.000 | 0.000 | 561 | 0 | 156 | 0 |
| Logistic Regression | 0.628 | 0.346 | 0.538 | 0.421 | 402 | 159 | 72 | 84 |
| Random Forest | 0.692 | 0.506 | 0.526 | 0.516 | 481 | 80 | 74 | 82 |

The forest missed 69 of 148 major-damage buildings, four of four minor-damage buildings and one of four destroyed buildings. The last two subgroups are too small for a dependable severity comparison. Forest scores are uncalibrated. Only 12 of the 35 test tiles had a damaged building, and 105 of the 156 positives came from two tiles. Both source satellite acquisition pairs occur in both partitions. All 156 test positives came from one acquisition pair. These results describe screened, annotated Florence buildings. Performance under another hurricane, acquisition or location remains unknown. [Full-precision results](results/historical_holdout_metrics.csv) · [Confusion matrices](results/confusion_matrices.png) · [Spatial summary](results/split_summary.json)

## Map the predictions in ArcGIS Pro

The ArcPy run on UCL Desktop assigned every building to one cell using its projected centroid. The forest misclassified **154 of 717 buildings (21.48%)** and missed **74 of 156 actually damaged buildings (47.44%)**. Of 33 occupied cells, 19 had at least 10 buildings and only four had at least 10 damaged buildings. That difference limits how finely we can compare missed damage across the region. [ArcGIS run summary](results/arcgis/run_summary.txt)

To reproduce the maps, transfer the ArcPy script and GeoJSON together to a Windows desktop with ArcGIS Pro. The guide covers the Python Window, four map layers, error grid and PDF exports. The final spatial layout includes an aerial basemap added for geographic context. The model used paired xBD imagery. [ArcPy script](arcgis_analysis.py) · [Prediction polygons](results/held_out_predictions.geojson) · [ArcGIS guide](ARCGIS_GUIDE.md)

<details>
<summary>Inspect the GeoJSON manually in ArcGIS Pro</summary>

1. Transfer [held_out_predictions.geojson](results/held_out_predictions.geojson) to a folder accessible from the UCL Citrix Windows desktop. Keep the `.geojson` extension. Only this file is needed for the prediction layer.
2. In ArcGIS Pro, open a map. Under **Analysis → Tools**, run **JSON To Features** with the transferred file, **Polygon** geometry, and an output such as `florence_predictions` in the project geodatabase. [Esri tool documentation](https://pro.arcgis.com/en/pro-app/latest/tool-reference/conversion/json-to-features.htm)
3. **Verify the import.** Expect **717 polygons**, 717 distinct `building_id` values, WGS 1984, and an extent of about **79.052°W–77.862°W, 33.616°N–34.892°N** in geographic coordinates. Zoom to the layer on a basemap. In the attribute table, `correct = 0` should select **154 errors**. Frequencies of `error_type` should be TN **481**, FP **80**, FN **74**, TP **82**. Clear any selection before checking the total.
4. **Compare and interpret.** Duplicate the layer and symbolise `actual_damage` and `predicted_damage` using the same two colours and extent. For an error map, symbolise `error_type` with distinct colours for missed damage (FN) and false alerts (FP), and neutral fills for correct predictions. Use `building_id` and `tile_id` to inspect the source image pair for an example of each error. Use the imagery to assess whether visible cloud, shadows or a local offset might explain an error cluster. [Esri unique-value symbology](https://pro.arcgis.com/en/pro-app/latest/help/mapping/layer-properties/unique-value.htm)
5. For the portfolio, export a layout with a title identifying Hurricane Florence and the previously observed holdout, a legend, scale bar and source credits. Record the acceptance counts and one observation from the map.

</details>

The local export was reopened and checked against the model outputs and source polygons. GeoJSON uses WGS84 longitude/latitude in decimal degrees. The xBD `lng_lat` values were used directly and their extent checked. The local annotations do not independently establish the datum. [GeoJSON specification](https://www.rfc-editor.org/rfc/rfc7946.html#section-4)

## Reproduce locally

Use Python 3.14.0 from the project root. The reference environment is arm64 macOS. Obtain the xBD challenge training data and place `images/` and `labels/` under `data/train/`. Keep the supplied split manifest alongside the scripts. [Dataset access](https://xview2.org/dataset) · [Pinned environment](requirements.txt)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_prepare
.venv/bin/python prepare.py --data data/train --out results
MPLCONFIGDIR=.venv/matplotlib .venv/bin/python evaluate.py --out results --manifest split_manifest.csv
```

The two scripts write the revised tables, figure and GeoJSON to `results/`. To compare reruns without replacing a previous one, pass the same new `--out` directory to both scripts. The regression fixtures cover split roofs, one-date boundary contact, holes, pixel-centre sampling and all 23 expected feature values. An independent check against raw imagery agreed across all 88,757 feature values in the eligible pool within 0.00000023. A separate end-to-end run reproduced all 11 revised output files byte for byte on the reference environment.

**Version history.** The original implementation, dependencies, README and all 11 outputs are preserved in [historical/v1](historical/v1/README.md). Its original ignore rules are saved as `gitignore.original`. To verify the archive on macOS, run `(cd historical/v1 && shasum -a 256 -c SHA256SUMS)`. The [technical audit](TECHNICAL_AUDIT.html) applies to that version. The four-column [manifest](split_manifest.csv) comes from its processed building table. The revised preparation adds interior-footprint filtering and higher-precision channel averaging. Evaluation reuses the recorded partition and adds training-only grouped validation and the single buffer check.

**Study order.** Begin with the research question and cohort above. Follow the [learning guide](LEARNING_GUIDE.md) through one annotated building, its 23 features, its split and fold, the metrics, then its GIS record.

## Attribution and redistribution

The xBD dataset was created for the xView2 challenge with imagery from the Maxar Open Data Program. Cite Ritwik Gupta, Richard Hosfelt, Sandra Sajeev, Nirav Patel, Bryce Goodman, Jigar Doshi, Eric Heim, Howie Choset and Matthew Gaston, *xBD: A Dataset for Assessing Building Damage from Satellite Imagery* (2019). This project selects Florence observations, filters footprints, groups severity labels, derives image features and adds model predictions. [Full-release paper](https://arxiv.org/abs/1911.09296) · [Official dataset and imagery attribution](https://xview2.org/dataset)

xView2 releases xBD under **CC BY-NC-SA 4.0**. When sharing covered material, retain attribution, link the licence, identify changes, use it for noncommercial purposes and distribute adaptations under the same licence. This includes the xBD-derived footprints and labels in the tables and GeoJSON and xBD imagery shown in the audit or a portfolio map. Preserve any separate basemap credits on exported layouts. Raw imagery is excluded from Git. [Official xBD licence statement](https://xview2.org/dataset) · [Creative Commons licence terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)
