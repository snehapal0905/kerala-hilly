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
