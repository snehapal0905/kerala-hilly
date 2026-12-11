FINAL MODEL - RF5 x time-series (geometric mean), saved 9 Dec 2026
=================================================================

Score = sqrt(RF5 score x TS score). Flag a patch when score >= 0.39.
A patch is flagged only when BOTH models agree.

Files
- rf5.joblib     deployed RF5 (5 random forests, Test 1 labels). Features: d_bright, feb, base, old_in, d_vv
- ts_et.joblib   ExtraTrees on 12 monthly Sentinel-1/2 features (ts_*), trained on 1519 labels
                 (Tests 1-3 + hilly 5 with the user's corrected labels of 9 Dec)
- config.json    features, threshold, training info
- train_save.py  rebuilds the two model files
- ts_for_new.py  makes the monthly time-series features for new villages (Google Earth Engine, project dynamic-baseline)
- score_new.py   scores new villages -> outputs/scores_geo.csv

Result on the hilly 5 (Maranalloor, Puthoor, Pilakkad, Velloor, Thirumittacode, corrected labels):
TP 117, FP 29, FN 75, TN 618  (precision 80%, recall 61%, accuracy 88%)
The threshold 0.39 was chosen on these villages, so new villages are the real test.

How to test on 5 new hilly villages
1. Make a folder like v4/thr5 (copy make_villages.py, extract.py, candidates.py) and set the 5 new villages.
   Run: make_villages.py -> extract.py -> candidates.py  => <folder>/outputs/cands.csv + cands.geojson
2. python ts_for_new.py <folder>     (monthly Oct 2024 - May 2026, a few minutes per village)
3. python score_new.py <folder>      => <folder>/outputs/scores_geo.csv (rf5, ts, score, flag)
4. Label the patches (before ~Feb 2025 vs after ~Apr/May 2026, judge only inside the patch;
   repainted roof = no change, extension = new) and compare TP/FP/FN/TN.
