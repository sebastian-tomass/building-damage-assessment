# Learning guide

Use this guide with one historical-test building UID from the [feature table](results/building_features.csv). Trace that UID from its two xBD JSON annotations to its pixel samples, split assignment, prediction and polygon on the map. The README gives the project results. This guide explains how to inspect the reasoning behind them.

**A building to follow.** In tile `hurricane-florence_00000070`, find UID `293cc860-bd3f-46a4-a81e-d1dc59822f78` in the pre- and post-disaster JSON files. Its post-event label is `major-damage`. The revised feature table assigns it to `test`, so its training CV fold is blank. The forest assigned a damage score of 0.209 and predicted undamaged. In ArcGIS Pro, selecting this UID should return one polygon with `error_type = 'FN'`. Use its paired image chips to ask which features might be sensitive to local conditions and how far the imagery supports an interpretation.

## 1. Identify the observation

**Read** [prepare.py](prepare.py), starting with the event and label definitions, `load_images` and `read_annotations`. The script uses `pathlib` and `json` for file and metadata checks, Pillow to decode PNGs, and NumPy for raster arrays.

**Transferable knowledge.** A raster chip is a rectangular grid of samples. A vector feature represents an object through vertices and attributes. A persistent ID links observations of an object through time. Distinguish the unit of prediction (one building footprint) from the unit of image acquisition (many chips may originate in one satellite scene).

**Project decision.** Identify pre/post files by event and tile, check image dimensions and metadata, and match annotations by UID within the tile. A building has pixel-space and geographic WKT representations for each date. Keep the post-disaster subtype as the reference label, drop `un-classified` and map minor, major and destroyed to the same damaged class. Matching UIDs establishes correspondence between records. Separate checks address whether the imagery and polygons line up.

**Questions.** Why would joining two feature lists by position be fragile? What question becomes impossible to answer after collapsing severity to a binary outcome? What would change if damaged-building footprints had to be detected from scratch?

## 2. Screen image pairs

**Read** `image_channels` and `alignment` in [prepare.py](prepare.py), then compare two rows of the tile-quality table. NumPy provides the array operations and SciPy supplies the Gaussian filter.

**Transferable knowledge.** Co-registration concerns which patches of ground two images depict at the same pixel coordinates. A displacement can turn comparisons of a single roof into comparisons of roof and road. Changes in cloud, shadow, acquisition angle or the actual building also influence apparent similarity.

**Project decision.** Compare brightness structure at the central part of each tile. Gaussian smoothing reduces fine noise before downsampling. Subtracting a more strongly smoothed image emphasises local contrasts. At each trial translation, a centred, normalised dot product measures correlation on equally sized windows. The grid runs from −16 to +16 original pixels on each axis in steps of four. A peak below 0.20 indicates a **weak match**. With a sufficiently high peak, a nonzero shift that improves on zero-shift correlation by at least 0.05 indicates a **suspected shift**. Exclude both categories. A pass provides tile-wide evidence of alignment, with sub-grid and local offsets still possible.

**Questions.** Why can flooding or clouds produce a weak match? What kinds of deformation will a translation grid miss? Why must the screening report include damaged and undamaged removal rates?

## 3. Select complete footprints and sample pixels

**Read** `check_footprints`, `is_complete_interior` and `footprint_mask` in [prepare.py](prepare.py). Shapely parses WKT and performs topology tests, intersections and point-in-polygon operations. NumPy creates the grid of pixel centres. The small polygon-with-a-hole fixture in [test_prepare.py](test_prepare.py) gives a worked example with known pixel membership and image values.

**Transferable knowledge.** Pixel-space x increases across columns and y increases down rows. A 1,024-pixel-wide chip occupies the interval from 0 to 1,024, with a final column centre at 1,023.5. Geographic coordinates use longitude and latitude in degrees. Polygon validity, positive area and coordinate plausibility answer different questions. Intersection-over-union is common area divided by combined area and takes values from zero to one.

**Project decision.** Check the pre/post geometries in each coordinate system. Require at least 0.95 intersection-over-union. Keep complete interiors only. A polygon touching or extending past a chip edge on either date, within 0.001 pixel, is excluded. One roof spanning two adjacent chips can have different UIDs and disjoint polygons. Edge exclusion addresses this failure mode without reconstructing roofs. It also excludes some complete buildings very near an edge, so report the population loss.

Use the shared footprint to select centres strictly inside both polygons. A masked building must contain at least five centres. The same row and column indices sample the two images. This geometric agreement is necessary for per-pixel differences, although roofs can still appear displaced within a passing tile.

**Questions.** Why can two annotations have intersection-over-union near one while their images remain misregistered? What happens to holes or a pixel centre exactly on a footprint boundary? Why can a UID- or polygon-overlap check miss a split roof?

## 4. Summarise each building

**Read** `PER_DATE`, `FEATURES`, `image_channels` and `extract` in [prepare.py](prepare.py). These names define the model input schema. The extractor accumulates per-channel means in double precision to reduce numerical error on large roofs. Compare its output with the named columns in the building feature table.

**Transferable knowledge.** Each building presents a different number of image pixels. Spatial summaries convert these variable-sized samples into one fixed-length vector. Colour and its variation describe the observed surface. Gradients describe local image contrast, which can capture roof edges, texture, shadow or clutter.

**Notation.** Let the bar denote the mean over the same masked pixels. R, G and B are image channel values divided by 255. Brightness is the weighted channel sum Y = 0.2126R + 0.7152G + 0.0722B. Gradient magnitude H is the square root of the sum of squared horizontal and vertical finite differences of Y, computed on the full chip before masking. Consequently, pixels near the footprint edge can reflect neighbouring surfaces. These are features of rendered RGB imagery. The pipeline has no calibration to physical surface reflectance.

| Predictor | Calculation | Interpretation for damage classification |
|---|---|---|
| `pre_red_mean` | Mean pre-event R | Baseline roof colour, including material and illumination. |
| `pre_green_mean` | Mean pre-event G | Baseline green-channel response, including vegetation within a footprint. |
| `pre_blue_mean` | Mean pre-event B | Baseline blue-channel response, including shadow and haze. |
| `pre_brightness_mean` | Mean pre-event Y | Typical roof brightness before the event. |
| `pre_brightness_sd` | Population standard deviation of pre-event Y | Initial within-roof variability, useful as a baseline for texture. |
| `pre_gradient_mean` | Mean pre-event H | Typical strength of local contrast before damage. |
| `pre_edge_density` | Fraction of pre-event H values above 0.08 | Share of initially high-contrast pixels. |
| `post_red_mean` | Mean post-event R | Surface colour after the event may reflect exposed material. |
| `post_green_mean` | Mean post-event G | The post-event surface or surrounding vegetation can change this response. |
| `post_blue_mean` | Mean post-event B | Visible water, material or acquisition differences can change this response. |
| `post_brightness_mean` | Mean post-event Y | Light or dark surfaces in the aftermath can influence this level. |
| `post_brightness_sd` | Population standard deviation of post-event Y | Mixed surfaces within the footprint may increase or decrease variation. |
| `post_gradient_mean` | Mean post-event H | Broken surfaces or debris can alter local contrast. |
| `post_edge_density` | Fraction of post-event H values above 0.08 | A larger or smaller share of strong edges may indicate structural change. |
| `delta_red_mean` | Post mean R minus pre mean R | Signed shift in the red component of the roof colour. |
| `delta_green_mean` | Post mean G minus pre mean G | Signed shift in green response across dates. |
| `delta_blue_mean` | Post mean B minus pre mean B | Signed shift in blue response across dates. |
| `delta_brightness_mean` | Post mean Y minus pre mean Y | Net darkening or brightening. |
| `delta_brightness_sd` | Post standard deviation of Y minus pre standard deviation of Y | Change in within-footprint brightness variability. |
| `delta_gradient_mean` | Post mean H minus pre mean H | Change in typical edge strength. |
| `delta_edge_density` | Post fraction above 0.08 minus pre fraction above 0.08 | Change in the share of high-contrast pixels. |
| `mean_absolute_brightness_change` | Mean of the absolute post-minus-pre Y at corresponding centres | Measures intensity change even when darkening and brightening cancel in the signed mean. |
| `mean_absolute_rgb_change` | Mean absolute post-minus-pre channel difference over centres and the three channels | Measures colour change even when compensating channel shifts leave mean brightness similar. |

**Project decision.** Retain this small fixed dictionary and use the explicit predictor names when fitting. Keep UIDs, tile IDs, WKT and reference labels for tracing results, grouping and evaluation. Several features are algebraically related. Brightness is a weighted sum of the channels, and signed changes derive from the date-specific summaries. Individual coefficients and feature ranks therefore need cautious interpretation.

**Questions.** Can two buildings have identical signed brightness changes but different absolute changes? Why can cloud increase edge density? Why is a brightness standard deviation a limited texture statistic?

## 5. Preserve the sample and define validation folds

**Read** `frozen_cohort`, `check_spatial_separation`, `check_split` and `cross_validate` in [evaluate.py](evaluate.py). The historical sample membership is recorded in [split_manifest.csv](split_manifest.csv). Shapely supplies a spatial index to check proximity and scikit-learn assigns grouped folds.

**Transferable knowledge.** Observations share information across space. Buildings from one chip share the same acquisition and local landscape. Nearby chips can share structures and appearance. Treating every building as statistically independent can overstate the diversity of an evaluation sample.

**Project decision.** Preserve the historical tile partition and the identities of its sampled buildings, then apply the complete-interior rule. The revised cohort contains 3,635 observations, including 2,918 training buildings and 717 historical test buildings. A spatial-index check flags any remaining cross-tile polygons within one approximate metre. The project uses tile ID as the group, and `StratifiedGroupKFold` attempts to balance class proportions while keeping each training tile in a single validation fold. The five-fold evaluation holds out a different set of training tiles in each fold, learns from the others and repeats until every training building has served as validation once. The historical test has already been observed. Describe its score as a comparison on that known partition.

**Questions.** Why would random five-fold validation on buildings answer a different question? Why is preserving tile membership insufficient if edge fragments survive? What does a fold mean represent when folds contain different numbers of buildings?

## 6. Fit and compare three classifiers

**Read** the model definitions in `evaluate` and the fit calls in `cross_validate` in [evaluate.py](evaluate.py). Scikit-learn provides the dummy, logistic and forest classifiers, the scaling pipeline and the metric functions.

**Transferable knowledge.** The majority-class rule sets a prevalence-dependent baseline. Logistic regression models log odds as a linear function of features. Scaling improves comparability of the penalty across feature units. Random Forest averages many decision trees that see resampled training data and random subsets of candidate predictors. Its splits can capture nonlinear responses and interactions.

**Project decision.** Fit each model within its corresponding training partition. For logistic regression the pipeline estimates feature means and scales there and applies them to validation or test rows. Balanced class weights give the less common class a larger weight based on the labels used in that fit. They change the objective without resampling individual buildings. The forest uses 200 trees and at least five training observations per leaf. The project uses the models' default class decision and fixed settings. Weighted scores can rank buildings for inspection, while a score of 0.7 has no demonstrated interpretation as a calibrated 70% risk.

**Questions.** Which statistics would leak information if scaling occurred before cross-validation? How do class weights affect fitting and what trade-off can result? Why might the forest and logistic regression have different false-positive counts?

## 7. Measure performance and spatial sensitivity

**Read** `scores`, `cross_validate` and `evaluate` in [evaluate.py](evaluate.py). Use a row in [cv_folds.csv](results/cv_folds.csv) to recalculate all four scores, then compare the fold means in [cv_summary.csv](results/cv_summary.csv). Scikit-learn counts actual/predicted combinations and computes the scores. SciPy's `cKDTree` finds nearest neighbours efficiently.

**Transferable knowledge.** With damaged as the positive class, TP and TN are correct decisions, FP is a false damage alert, and FN is a missed damaged building. Precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is 2TP/(2TP+FP+FN). Balanced accuracy is the mean of damaged recall and undamaged recall, where the latter is TN/(TN+FP). Precision depends on class prevalence. The majority dummy predicts zero damaged buildings on these splits, so the scoring convention assigns it zero precision and F1. Its balanced accuracy is 0.5.

**Project decision.** Compare the unweighted mean and sample standard deviation of the five fold scores. The standard deviation describes fold-to-fold variation across this study area. As one sensitivity check, repeat the forest on the same validation folds after removing training buildings with a centroid within 500 m of any validation centroid. The distance calculation uses a fixed reference point at 78.5°W, 34°N. It converts latitude differences to approximate metres and scales longitude differences by the cosine of 34° to account for meridians converging toward the poles. The buffer improves separation but also changes training size and composition. Interpret the comparison in terms of both effects.

Finally refit each classifier using all retained training rows. Read the three confusion matrices with actual labels on the vertical axis. Compare false alerts and misses as well as the summary scores. Forest importance attributes the weighted decrease in class impurity at each training split to the feature used there. The implementation combines these contributions across trees and normalises them to sum to one. Correlated predictors can substitute for each other, and a strong split can reflect geography or acquisition conditions as well as damage.

**Questions.** When would missing a damaged building and falsely flagging an undamaged building have different costs? Why do 500 m of centroid separation and 500 m of footprint-edge separation differ? Why is a high feature importance insufficient evidence of a physical damage mechanism?

## 8. Bring the predictions into GIS

**Read** the local `export_predictions` function, then follow one building through the ArcPy workflow on UCL Desktop. Shapely supplies polygon orientation and mapping, Python's `json` serialises the feature collection, and ArcGIS Pro imports and projects the footprints for spatial analysis. [Local export](evaluate.py) · [ArcPy script](arcgis_analysis.py) · [ArcGIS guide and acceptance checks](ARCGIS_GUIDE.md)

**Transferable knowledge.** A feature combines geometry and named attributes. The coordinate reference system specifies how geometry relates to the Earth. Pixel coordinates are meaningful only inside their image. For this map, GeoJSON expects WGS84 geographic position in longitude, latitude order. GeoJSON uses decimal degrees, which are unsuitable as a direct distance unit in metres. [GeoJSON coordinate reference system](https://www.rfc-editor.org/rfc/rfc7946.html#section-4)

**Project decision.** Export each historical-test building's geographic polygon with its UID, tile, source label, actual and forest-predicted binary labels, score, correctness and error type. The export checks polygon validity, bounds, Carolina extent and agreement with the source geometry and prediction record after reopening the file. The datum of the supplied longitude/latitude field is treated as WGS84. Plausible coordinates alone cannot independently establish the datum.

On UCL Desktop, inspect whether the polygons land in the expected study area. Symbolise by predicted class, then by `error_type` to distinguish missed damage (FN) from false alerts (FP). Compare attribute counts with the corresponding confusion matrix. Apparent error clusters can reflect repeat scene conditions, spatially clustered damage, or local cloud. The map can guide inspection of individual image pairs, but a spatial pattern alone cannot establish its cause.

Find the example building's `grid_id` in the projected layer and look up that cell in `error_grid`. Compare the denominator for overall error (all sampled buildings) with the denominator for the false-negative rate (actually damaged buildings). A cell can have enough observations for the first rate and very few for the second.

**Questions.** Which stored geometry should ArcGIS receive and why? Which checks would detect swapped coordinate axes? What could make buildings appear offset from a basemap even if the export preserved every source vertex?
