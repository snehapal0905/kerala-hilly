WAYANAD NEW BUILT-UP DETECTION - FINAL OUTPUTS (2 Dec 2026)
Method: "Kerala New Built-up Detection: Final Methodology (No Model)" (Deepti, 2 Dec 2026)
Change: season 2025 (Dec 2024-Mar 2025) vs season 2026 (Dec 2025-Mar 2026); baseline seasons 2021-2024.

INPUTS
- Earth Engine run (Steps 1-12, 19): WAYANAD_production_04_sites_all.geojson, 42,258 candidate sites
- Deepti's files: DISTRICT_BOUNDARY.csv (Wayanad outline), Census Village Boundary.csv (49 Wayanad villages),
  Pin Code Boundary.csv (41 pincode areas touching Wayanad), Kerala_Districts_Analysis.xlsx (Wayanad = Hilly, ~85%)

STEPS APPLIED HERE (13-16, 18, 20), exactly as in the methodology
- District: sites outside Deepti's Wayanad outline removed (2,155)
- Step 13 shape: road = length/width > 4 AND width < 15 m, measured on each site's real geometry
  (minimum rotated rectangle). Large blocks > 1 ha go to the review list, not the ranking.
- Step 12 persistence: radar + greenness + Dynamic World flags from Earth Engine; all three must pass
- Step 15 tiers (on persistent sites): A = >= 4 signals, B = 3, C = 2
- Step 16 human check list: every Tier A and B site, with village, pincode and map link
- Step 18 accuracy: precision sample (up to 200 per tier) and 100 random 500 m recall cells
- Step 20 ranking: each Deepti village -> new hectares, number of sites, recency (share dated in the last
  6 months of the window); percentile within terrain group (all Wayanad villages = hilly); average of three

RESULT
- Sites: 39,790 rejected as not persistent, 291 roads, 2,155 outside district, 22 kept
- Kept: Tier A 1, Tier B 6, Tier C 15. Tier A/B sites in 7 villages.

FILES
- WAYANAD_villages_ranked.csv / .geojson   village ranking (main deliverable)
- WAYANAD_production_06_tierAB_human_check.csv   sites for the person to confirm (fill confirmed column)
- WAYANAD_production_04b_kept_sites.geojson   kept sites map layer (open with village ranking in QGIS)
- WAYANAD_production_05_sites_all_table.csv   every candidate site with its status and reason flags
- WAYANAD_production_06b_large_blocks_review.csv, 07_precision_sample, 08_recall_sample_cells
- before_after_images/   Esri Wayback high-res before (2024-11-18) vs after (2026-11-18), red circle = site
- Sentinel-2 before/after GeoTIFFs (11, 12) are in the TCET account's kerala- buildups folder.
- scripts/   the Python used for these steps (re-runnable)

CAVEATS (tell Deepti)
1. Very few sites survive persistence: 37,000 of the 39,790 rejected sites never showed even one month of
   radar above pre-change level + 2 sigma. The radar threshold is a starting value; the methodology says to
   tune it with the backtest (Step 17, MODE = 'backtest'), which has not been run yet.
2. The rainfall + cloud check kept only February, so each season is one month (noisier).
3. Human check is still pending: no site is "confirmed" yet. In the images, the Tier A site (Anchukunnu)
   shows tree canopy with no clear new roof; several others show fresh land clearing.
