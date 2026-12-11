WAYANAD PILOT - DYNAMIC WORLD NEW BUILT-UP, 5 VILLAGES (run 3 Dec 2026)
Villages (Deepti's census file): Muttil South, Purakkadi, Kunnathidavaka, Sulthanbathery, Edavaka = 138 km2
Clear months (same in both years, Cloud Score+ >= 0.6): Jan, Feb, Mar, Nov. Baseline 2025, change 2026.
Rules (Deepti): existing = built25>=0.3 & crops25<0.2 ; new = built25<0.3 & built26>=0.3 & crops fell ;
possible = built25<0.15 & built26 0.15-0.3 & rise>=0.1 & crops fell. H3 res 11 (~2,150 m2). Hex new if >=2 new pixels.

RESULTS
Pixels 1,380,979 | no-data 0.9% | hexes 64,949
Hex classes: new 5,148 | possible 653 | existing 11,013 | none 47,566 | no_data 569
Photo check (Esri Wayback before 2025-03-27, after release 2026-11-18), first-pass labels by Claude, to be confirmed:
  Deepti rule as given : 0 real new of 12 checked (9 existing houses, 2 no change, 1 unclear) -> precision 0% (95% CI 0-24%)
  Strict rule C (built25<0.1, built26>=0.35, built_freq25=0, built_freq26>=0.3): 99 hexes; 1 construction + 1 possible new of 20 -> ~10% (CI ~3-30%)
Why: the "new" pixels are mostly existing houses whose 2025 built score was just under 0.3 (median 0.22) and crossed 0.3 in 2026 by noise.
Small houses under tree canopy mix with trees in a 10 m pixel, so DW built jumps 0.2-0.35 year to year.
Threshold sweep 0.20-0.40 changes new pixels only from 27k to 35k -> problem is resolution, not the threshold value.
Model NOT trained: only 1-2 true positives found; too few to learn from.

FILES
village_summary.csv        per village hex/hectare counts
validation_checks.csv      Open Buildings cross-check + threshold sweep
months_check.csv           clear observations per month, months selected
hex_table_r11.zip          full H3 hexagon table (64,949 rows)
new_possible_hexes.geojson map layer (open in QGIS or geojson.io)
label_sheet.csv            350 stratified hexes for photo labelling (first 12 pre-labelled)
strict_label_sheet.csv     40 hexes from stricter rules (24 pre-labelled)
label_chips_partN.zip      350 before/after photos (red hexagon = detection)
strict_chips.zip           40 photos for stricter rules
pilot_villages_map.png     map of the 5 villages
Pixel table (86 MB) kept on laptop: Downloads/wayanad_final/dw_model/outputs/pixel_table.csv.gz
