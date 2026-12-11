# 01 Wayanad: rule-based method (no model), 2 Dec 2026
District-wide run of Deepti's no-model methodology on Wayanad: Earth Engine candidate sites, shape/road filter, persistence check (radar + greenness + Dynamic World), tiers A/B/C, accuracy sample checked on Wayback photos.
Folders: scripts/ (accuracy, before/after, outputs builder, slope) and outputs/ (sites, tiers, accuracy, false-positive causes, village ranking). Photo chips and rasters are not included.

# 02 Dynamic World pilot and DW model v2, Dec 2026
Wayanad 5-village Dynamic World pilot (Deepti's DW rules, strict rule tests), Ernakulam cards, Google Earth comparison, and the first DW-based model (v2_*.py).
See dw_model/upload/README_RESULTS.txt for the pilot numbers. Label photo chips (.jpg) and rasters (.tif) are not included.

# 03 Test 1 (v3 folder): first labelled 5-village sample
Villages: Kiralur, Kizhakkoth, Kuttiadi, Manjapra, Mookkannoor (training group T1, 234 patches, 51 real).
extract.py -> candidates.py -> chips.py -> models.py / final.py (rule and model experiments) -> report.py.

# 04 Test 2 (v3b folder)
Villages: Parudur, Pattannur, Perumpadappa, Thalayazham, Vellanad (training group T2, 237 patches, 76 real).

# 05 Test 3 (v3c folder)
Villages: Chempu, Ezhikkara, Karumathra, Malapattam, Veliyankode (training group T3, 209 patches, 50 real).

# 06 v4 experiments
All model experiments after Test 3: rolling 5 ('hill', mislabelled as hilly; really rolling 3-8 deg), new5, best5 and fresh5 unseen tests, time-series features (ts/), Dec-Mar features (decmar/), CNN and benchmark tries, out-of-fold training table (p70/oof2.csv), checker pages and reports.

# 07 final_model_geo (9 Dec 2026)
score = sqrt(RF5 x TS), flag if >= 0.39. RF5 = 5 random forests on d_bright, feb, base, old_in, d_vv (Test 1 labels); TS = ExtraTrees on 12 monthly features (1,519 labels).
Hilly-5 (corrected labels): TP 117, FP 29, FN 75, TN 618 (P 80%, R 61%); threshold was tuned there.

# 08 Ensemble v2 (10 Dec 2026)
score = ( sqrt(RF5 x TS) + ET33 ) / 2, threshold 0.41, 1,905 labels (465 real). Adds ET33 (33 features) to the geo model.

# 09 Ensemble v3 (11 Dec 2026) + hilly and rolling tests
score = ( sqrt(RF5 x TS) + ET32 ) / 2, threshold 0.41; feb replaced by dm_mean (Dec-Mar mean DW built rise).
kerala_hilly/: 232 hilly villages, photo-date check, 19 tested villages (P 57%, R 67%).
kerala_rolling2/: 10 new inland rolling villages (P 65%, R 67%).
econ/: night lights and Open Buildings trend for hilly villages. docs/: methodology and full explanation PDFs.
