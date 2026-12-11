# 07 final_model_geo (9 Dec 2026)
score = sqrt(RF5 x TS), flag if >= 0.39. RF5 = 5 random forests on d_bright, feb, base, old_in, d_vv (Test 1 labels); TS = ExtraTrees on 12 monthly features (1,519 labels).
Hilly-5 (corrected labels): TP 117, FP 29, FN 75, TN 618 (P 80%, R 61%); threshold was tuned there.
