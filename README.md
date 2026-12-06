# Building damage after Hurricane Florence

Can simple measurements of a building’s colour, brightness and texture in paired satellite images distinguish damaged from undamaged buildings? Current xBD footprints and the scikit-learn library were used to analyse 169 tiles. Tile-level 5-fold cross-validation produced a mean balanced accuracy of 0.697 for the Random Forest. When validation and training buildings were ~500m apart, mean balanced accuracy was reduced to 0.663.

ArcGIS Pro 3.5.3 produced 717 predictions for out-of-sample buildings within 35 tiles. The graph on the left illustrates the percentage of errors per 2km grid cell. The example on the right depicts the results for one tile. Purple indicators show the 4 omissions and amber indicates 1 erroneous alert. [Compare reference and predicted damage (PDF)](results/arcgis/damage_comparison_final.pdf) · [Spatial errors (PDF)](results/arcgis/spatial_errors_final.pdf)

[![Hurricane Florence error rates by grid cell and building outcomes over an aerial basemap](results/arcgis/spatial_errors_preview.png)](results/arcgis/spatial_errors_final.pdf)

## Data and screening

Hurricane Florence data was utilised from the xBD challenge training data download. Each of the 319 tiles include pre- and post- event RGB 1024x1024 pixel PNGs and JSON metadata for each date. Polygon data is also given for each pixel and for both longitude and latitude. Images are correlated with metadata and polygons are merged by building UID. The post-event reference label maps `no-damage` to **undamaged** and `minor-damage`, `major-damage` and `destroyed` to **damaged**. From the 6,446 annotated data points, 326 are of an unknown category and are thus omitted. Target mask PNGs are not required for this footprint analysis. [xBD dataset](https://xview2.org/dataset) · [Gupta et al., 2019](https://arxiv.org/abs/1911.09296)

A tile-level process analyses the correlation of local luminance patterns for shifts of up to 16 pixels in both x and y directions (every 4 pixels). Poor correlation (< 0.20) indicates a poor alignment. Where the maximum correlation is ≥0.20, a non-zero shift with an increased correlation of ≥0.05 compared to zero shift suggests misalignment. These are both disregarded. Images are then resampled to the specified locations.

| Screen outcome | Tile pairs | Undamaged | Damaged | Damaged share of classified buildings |
|---|---:|---:|---:|---:|
| Passed | 175 | 3,413 | 944 | 21.7% |
| Suspected shift | 75 | 1,261 | 93 | 6.9% |
| Weak match | 69 | 15 | 394 | 96.3% |

34.0% and 27.2% of damaged and non-damaged buildings were excluded. Poorly-matching tiles included 394 damaged buildings from 409 assessments. Factors such as flood, cloud cover and movement can impact matching. The screen alters the population being analysed. Local misregistration can also occur in tiles. [Tile diagnostics](results/tile_quality.csv) · [Exclusions by label](results/preparation_summary.json)

## Process

1. **Check the four polygons per UID.** Only include assessments where the building has a suitable shaped polygon. Both pre- and post-event spatial information must be geographically reasonable. Intersection-over-union values should be ≥0.95 for both pre- and post-event in each spatial system. Within the moving images, 107 assessed buildings were excluded due to poor pixel overlap.
2. **Keep complete interior buildings.** The audit revealed that building roofs were divided between neighbouring tiles with differing UIDs. Discard all buildings where either pre- or post-event spatial information even slightly (within 0.001 pixels) intersects with a tile boundary. This excludes 391 of the 4,250 initially suitable assessments, resulting in 3,859. All 31 audit-identified (including 12 from the initial division) building pairs were also discarded. Loss of buildings is therefore incurred when large roofs straddle chip boundaries. [Historical audit with stitched roof examples](TECHNICAL_AUDIT.html)
3. **Sample a common footprint.** Only utilise pixels whose location is wholly within the area of overlap of both spatial data sets. A minimum of five such pixels is necessary. For each date, calculate statistics for red, green and blue values together with an average luminance. Find the standard deviation of luminance and average of the absolute value of the gradient. Determine also the proportion of pixels where the gradient absolute value is >0.08. Subtract pre-event from post-event values to generate seven further variables. Finally, determine the mean absolute change in brightness and RGB values on a pixel-by-pixel basis. Altogether 23 variables are thus available. Gradients are analysed prior to masking so that neighbouring pixels can affect boundary areas. Using double-precision data minimises rounding issues particularly for large roofs. Building identifiers, types and tile allocations are not used as variables. [Preparation code](prepare.py) · [Feature dictionary](LEARNING_GUIDE.md#4-summarise-each-building)
4. **Preserve the original partition.** Identify the intersection of suitable and previously selected UIDs. Maintain the original side allocation for each retained UID. Consequently, 365 individuals from the initial group are discarded. There are then 224 suitable, non-sampled buildings from outside the initial group. No additional sampling or optimisation of division is necessary. An analysis of space identified no pairs of model assessments which straddled tile boundaries within around 1m. Of the 3,635 model assessments, this was true for none. [Fixed split manifest](split_manifest.csv) · [Processed feature table and fold assignments](results/building_features.csv)

| Revised partition | Tiles | Undamaged | Damaged | Buildings |
|---|---:|---:|---:|---:|
| Training | 134 | 2,294 | 624 | 2,918 |
| Previously observed test | 35 | 561 | 156 | 717 |

## Model evaluation

Five-fold validation on the 2,918 training observations is the main comparison. Tiles are grouped and the class distribution standardised. All models have identical grouping. Logistic Regression includes a standard scaler during model training. Logistic Regression and Random Forest also apply class-balanced training weights. The forest has 200 trees, a minimum of 5 training points per leaf and 1 CPU. Default model, class and seed (42) settings were used.

| Model | Balanced accuracy, mean ± SD | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority Dummy | 0.500 ± 0.000 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.666 ± 0.017 | 0.357 | 0.659 | 0.461 |
| Random Forest | **0.697 ± 0.026** | **0.468** | 0.574 | **0.511** |
| Random Forest with 500 m buffer | 0.663 ± 0.032 | 0.431 | 0.508 | 0.464 |

Precision, recall and F1 relate to badly damaged buildings. Balanced accuracy is the average of class recalls. Each group has an equal contribution to the mean. SD is a measure of group spread. Dummy produced no positive predictions so had zero precision. Logistic Regression identified more badly damaged buildings than Dummy. The forest produced the least false positives and had the best mean F1 score. Post-event mean gradient, gradient mean variation and post-event edge density were most important in model training – all relate to contrast and texture. They can indicate both collection circumstances and building damage.[Fold scores and support](results/cv_folds.csv) · [Means and SDs for all metrics](results/cv_summary.csv) · [Forest importance](results/forest_importance.csv)

**Spatial sensitivity.** As for the forest alone, utilise identical validation groups. Exclude training group buildings whose centroid is less than 500m from a validation group centroid. Distances are calculated using a local plane at 34°N. Between 273-480 training buildings were excluded from each group. This led to a mean balanced accuracy reduction of 0.034. Both spatial distribution and the training group’s characteristics differed.

**Previously observed test partition.** All models were retrained using the complete remaining training data. The 717 points form a sub-set of the test data analysed in version 1. Model scores inform us about map predictions and allow for historical analysis.

| Model | Balanced accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority Dummy | 0.500 | 0.000 | 0.000 | 0.000 | 561 | 0 | 156 | 0 |
| Logistic Regression | 0.628 | 0.346 | 0.538 | 0.421 | 402 | 159 | 72 | 84 |
| Random Forest | 0.692 | 0.506 | 0.526 | 0.516 | 481 | 80 | 74 | 82 |

The forest failed to identify 69 of 148 badly damaged, four of four lightly damaged and one of four completely destroyed buildings. The final two categories are too small for a reliable analysis of damage severity. Forest model outputs are not normalised. Of the 35 test tiles, only 12 contained a damaged building. Furthermore, 105 positive predictions originated from just 2 tiles. Both satellite collection instances are present in both the training and validation groups. All 156 test positives originated from one satellite collection instance. These findings concern manually checked, annotated buildings in Florence. It is unclear how well models would perform in another hurricane, for a different satellite collection or in a different area. [Full-precision results](results/historical_holdout_metrics.csv) · [Confusion matrices](results/confusion_matrices.png) · [Spatial summary](results/split_summary.json)

## Map the predictions in ArcGIS Pro

The ArcPy run on UCL Desktop assigned every building to one cell using its projected centroid. The forest misclassified 154 of 717 buildings (21.48%) and missed 74 of 156 actually damaged buildings (47.44%). Of 33 occupied cells, 19 had at least 10 buildings and only four had at least 10 damaged buildings. That difference limits how finely we can compare missed damage across the region. [ArcGIS run summary](results/arcgis/run_summary.txt)

To reproduce the maps, transfer the ArcPy script and GeoJSON together to a Windows desktop with ArcGIS Pro. The guide covers the Python Window, four map layers, error grid and PDF exports. The final spatial layout includes an aerial basemap added for geographic context. The model used paired xBD imagery. [ArcPy script](arcgis_analysis.py) · [Prediction polygons](results/held_out_predictions.geojson) · [ArcGIS guide](ARCGIS_GUIDE.md)

<details>
<summary>Inspect the GeoJSON manually in ArcGIS Pro</summary>

1. Transfer [held_out_predictions.geojson](results/held_out_predictions.geojson) to a folder accessible from the UCL Citrix Windows desktop. Keep the `.geojson` extension. Only this file is needed for the prediction layer.
2. In ArcGIS Pro, open a map. Under **Analysis → Tools**, run **JSON To Features** with the transferred file, **Polygon** geometry, and an output such as `florence_predictions` in the project geodatabase. [Esri tool documentation](https://pro.arcgis.com/en/pro-app/latest/tool-reference/conversion/json-to-features.htm)
3. **Verify the import.** Expect **717 polygons**, 717 distinct `building_id` values, WGS 1984, and an extent of about **79.052°W–77.862°W, 33.616°N–34.892°N** in geographic coordinates. Zoom to the layer on a basemap. In the attribute table, `correct = 0` should select **154 errors**. Frequencies of `error_type` should be TN **481**, FP **80**, FN **74**, TP **82**. Clear any selection before checking the total.
4. **Compare and interpret.** Duplicate the layer and symbolise `actual_damage` and `predicted_damage` using the same two colours and extent. For an error map, symbolise `error_type` with distinct colours for missed damage (FN) and false alerts (FP), and neutral fills for correct predictions. Use `building_id` and `tile_id` to inspect the source image pair for an example of each error. Use the imagery to assess whether visible cloud, shadows or a local offset might explain an error cluster. [Esri unique-value symbology](https://pro.arcgis.com/en/pro-app/latest/help/mapping/layer-properties/unique-value.htm)
5. For the portfolio, export a layout with a title identifying Hurricane Florence and the previously observed holdout, a legend, scale bar and source credits. Record the acceptance counts and one observation from the map.

## Attribution

The xBD dataset was created for the xView2 challenge with imagery from the Maxar Open Data Program. Ritwik Gupta, Richard Hosfelt, Sandra Sajeev, Nirav Patel, Bryce Goodman, Jigar Doshi, Eric Heim, Howie Choset and Matthew Gaston, *xBD: A Dataset for Assessing Building Damage from Satellite Imagery* (2019). This project selects Florence observations, filters footprints, groups severity labels, derives image features and adds model predictions. [Full-release paper](https://arxiv.org/abs/1911.09296) · [Official dataset and imagery attribution](https://xview2.org/dataset)

[Official xBD licence statement](https://xview2.org/dataset) · [Creative Commons licence terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)
