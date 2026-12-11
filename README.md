# Kerala new built-up change detection: Ensemble v3

This project finds **new built-up areas** (new buildings and cleared land) in Kerala villages. It compares two dry seasons:

- **Before:** Nov 2024 to Mar 2025
- **After:** Nov 2025 to Mar 2026

It uses Sentinel-2, Sentinel-1 and Dynamic World data from Google Earth Engine. A frozen ensemble model scores each candidate patch, and the results are checked against Esri Wayback high-resolution photos.

---

## Pipeline

```
 Census village boundary (WKT)
            │
            ▼
 1. make_villages.py   ── village polygons for the chosen list ──► data/villages.geojson
            │
            ▼
 2. extract_tiles.py   ── Earth Engine, ~5 km tiles, merged per village
            │              P0 = Nov 2024 to Mar 2025 composite, P1 = Nov 2025 to Mar 2026 composite
            │              static = slope, old built-up mask, etc.
            ▼              ──► data/<village>_P0.tif, _P1.tif, _static.tif
 3. candidates.py      ── loose candidate gate (DW built rise + brightness change),
            │              connected patches, per-patch features, village drift removed
            ▼              ──► outputs/cands.csv, outputs/cands.geojson
 4. ts_hilly.py        ── monthly Sentinel-2 time series (Oct 2024 to May 2026) per patch
            │              ──► outputs/ts_features.csv
            ▼
 5. score_v3.py        ── frozen Ensemble v3 (model/) ──► outputs/scores_v3.csv
            │              score = ( sqrt(RF5 × TS) + ET32 ) / 2,  flag if score ≥ 0.41
            ▼
 6. Evaluation         ── Wayback before/after chips ──► human labels ──► TP / TN / FP / FN
```

### The model (`model/`)

| Part | What it is |
|---|---|
| **RF5** | 5 random forests (500 trees each) on 5 features: `d_bright`, `dm_mean`, `base`, `old_in`, `d_vv` |
| **TS** | Classifier on the monthly time-series features |
| **ET32** | Extra-trees model on 32 patch + time-series features |
| **Score** | `( sqrt(RF5 × TS) + ET32 ) / 2` |
| **Threshold** | **0.41** |

- **Training data:** 1,905 labelled patches (465 real changes) from 25 villages. All of them are plain or rolling terrain (patch slope 3–8°).
- **Rebuilding:** `model/freeze.py` rebuilds the saved models. `model/config.json` holds the settings.
- **Key feature:** `dm_mean` is the mean Dynamic World built-up rise over Dec, Jan, Feb and Mar, with village-level drift removed.

### Terrain classes (`pipeline/slope.py`)

Classes are based on the median slope of each village:

| Class | Median slope |
|---|---|
| Plain | < 5° |
| Rolling | 5–10° |
| Hilly | ≥ 10° |

### Evaluation method (`evaluation/`)

1. **Photo dates.** `recheck_dates.py` checks the Wayback photo dates at 20 points per village. A village is only tested where a Dec 2025 or later photo exists.
2. **Before/after chips.** `sample*.py` picks the before and after Wayback releases. `make*.py` builds the before/after chip sheets with the patch outline drawn on.
3. **Labels.** Each patch gets one label:
   - `N`: new building
   - `C`: cleared land
   - `O`: no change
   - `U`: unsure, excluded from the counts
4. **Positive class.** A patch counts as positive if it is `N` or `C`.
5. **Scoring.** `score60.py` and `eval9.py` count TP, TN, FP and FN per village at threshold 0.41.
   - Counting is at candidate-patch level.
6. **Unsure review.** `build_unsure.py` makes a review page for the unsure patches. The photos load live from Wayback, and the page exports a CSV.

---

## Results at threshold 0.41 (unseen villages, none used in training)

### Hilly villages (median slope ≥ 10°)

Out of 232 hilly villages:
- 18 have a Dec 2025 or later Wayback photo;
- 32 have only an Oct–Nov 2025 photo;
- the rest have no new photo yet.

| Set | Villages | TP | TN | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Hilly set 1 (labels reviewed by hand) | 10 | 215 | 605 | 161 | 88 | 57% | 71% |
| Hilly set 2 | 9 | 21 | 106 | 15 | 26 | 58% | 45% |
| **All hilly** | **19** | **236** | **711** | **176** | **114** | **57%** | **67%** |

### Rolling villages (median slope 5–10°, inland, not coastal)

| Village | District | TP | TN | FP | FN | P | R |
|---|---|---|---|---|---|---|---|
| Aruvikkara | Thiruvananthapuram | 13 | 33 | 8 | 4 | 62% | 76% |
| Chuzhali | Kannur | 17 | 26 | 7 | 9 | 71% | 65% |
| Kannavam | Kannur | 14 | 18 | 4 | 5 | 78% | 74% |
| Kayaralam | Kannur | 13 | 29 | 7 | 8 | 65% | 62% |
| Kuttiyeri | Kannur | 11 | 31 | 10 | 7 | 52% | 61% |
| Manikkal | Thiruvananthapuram | 3 | 48 | 6 | 1 | 33% | 75% |
| Nellanad | Thiruvananthapuram | 8 | 32 | 5 | 9 | 62% | 47% |
| Panniyoor | Kannur | 18 | 25 | 5 | 7 | 78% | 72% |
| Theakada | Thiruvananthapuram | 6 | 45 | 5 | 2 | 55% | 75% |
| Vamanapuram | Thiruvananthapuram | 14 | 32 | 5 | 5 | 74% | 74% |
| **Total** | | **117** | **319** | **62** | **57** | **65%** | **67%** |

- This sample is 60 random candidate patches per village (all 47 in Kannavam).
- 32 unsure patches are excluded and are pending review.
- At threshold 0.30 the rolling set gives P 55%, R 80%.

---

## Repository layout

```
model/        frozen Ensemble v3 (models.joblib, rf5.joblib, config.json, freeze.py)
pipeline/     steps 1–5 + village picking (pick.py) and slope classes (slope.py)
evaluation/   Wayback date check, chip sheets, scoring, unsure-review page, retrain test
results/
  hilly/      village list, labels + scores per patch, photo availability, retrain test
  rolling/    village list, scores for all candidates, labels for the tested sample
```

## Running on new villages

```bash
pip install -r requirements.txt
earthengine authenticate          # needs an Earth Engine project
# put the village list (district, taluk, village_code, village_name, ...) in hilly_list.csv
python pipeline/make_villages.py
python pipeline/extract_tiles.py
python pipeline/candidates.py
python pipeline/ts_hilly.py .
python pipeline/score_v3.py       # expects the model at ../final_model_v3/ (or edit the path to model/)
```

Some scripts still contain absolute Windows paths from the original workspace, such as the census boundary CSV and the Wayback config. Change them to match your machine.
