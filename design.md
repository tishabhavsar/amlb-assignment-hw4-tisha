# HW4 design note

## 1. Idea in one paragraph
Investors get free 16-number vectors learned from who held what. A stock's vector is *computed from its content* (what the company does, plus a "new listing" flag), and, for stocks that already have holders, is corrected by a learned per-stock term. Because 2026 listings have no holdings, they are placed in the space using only their pre-IPO prospectus text and SIC code.

## 2. Data and cutoffs
* **Holdings.** Only rows with `filing_date` ≤ 2026-03-02 are read (filtered in `make_vectors.py`; the supplied file's latest filing is 2026-02-27). All four 2025 quarters are used.
* **External text** (`external.parquet`, built by `fetch_external.py`, SEC User-Agent with my name/email, ≤5 requests/s):
  * established stocks: latest 10-K/20-F filed ≤ 2026-03-02;
  * 2025H2 and 2026 listings: latest S-1/F-1 (or amendment) filed **strictly before the IPO date**. Confidential DRS filings were never used (not public then). When a filing's main file is only a fee exhibit, the largest document in that filing is used.
  * SIC code is read from the filing's *own* SGML header (as of filing), not from today's EDGAR record (two companies differ).
  * Text: ~14,000 characters starting at the business/summary section; embedded with **bge-base-en-v1.5** (pinned revision, run locally) in four 300-word chunks, averaged. all-mpnet and gte-base were tried; bge was best or tied.

## 3. Vectors
Content of stock s: c_s = [first 16 principal components of the text embedding (fit on the 197 texts, no labels), 0.3·one-hot SIC-2, 0.3·one-hot SIC-3, new-listing flag].
Stock vector q_s = W·c_s + r_s, where r_s exists only for stocks with holdings (warm) and is **randomly dropped half the time in training**, so W alone must place a stock; investor vector p_m is free.
Score = τ·cos(p_m, q_s) + b, trained with weighted binary cross-entropy over every (investor that filed that quarter, stock already trading) cell of the four 2025 quarter-ends, with later quarters weighted more (0.25/0.5/0.75/1), positives weighted 8× (so a non-holding is weak evidence), L2 penalties, 250 Adam steps. Listings that nobody ever held are removed from training. Five seeds are trained, rotated onto seed 0 by orthogonal Procrustes (cosine is unchanged by rotation) and averaged. Everything runs in float64 with fixed seeds; two runs gave identical tables.
Cold stocks (all 44 2026 listings) get q_s = W·c_s; warm stocks get the correction too.

## 4. Why 16 dimensions, and why these choices
16 is fixed by the brief. I checked that it is not wasteful: on the "new holdings" task, a rank-16 SVD reconstruction (AUC 0.660) beat rank 8 (0.644), 32 (0.616) and 64 (0.619). Text PCA components: 12 and 16 were similar; 24 slightly worse; 48 overfit badly (Test-2 analogue 0.53). Choices were made on the leak-free simulations below; differences under ~0.02 are noise.

## 5. How I tested (everything fit only on information public at the simulated date)
1. **Time split.** Decision date 2025-11-20: train on Q1–Q3 filings public then; test the listings of Oct–Dec 2025 against December holdings (Test 1/2 analogue) and new December positions in stocks trading at September (Test 3 analogue).
2. **Cold-start cross-validation.** Hide all holdings of a quarter of the 2025H2 listings, place them from content alone, score against their first quarter-end after listing. 22 listings have at least 3 holders; two random repeats give 44 scored cases and 101 Test-2 pairs.

| Model | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Final method, time split (6 listings, 131 investors) | 0.93 | 0.82 | 0.68 |
| Final method, cold-start CV (22 listings × 2 repeats, 101 pairs) | 0.89 | 0.73 | n/a |
| Holdings-only SVD, new stocks = centroid | 0.82 | 0.50 | 0.65 |
| Popularity only | n/a | n/a | 0.55 |

What mattered: the new-listing flag (Test 1: 0.85 → 0.64 without it, because the investors who buy listings are a distinct group, correlated -0.25 with holding many established stocks); dropping the per-stock term at random (without it Test 1 fell to ~0.75, since W then never learns to place stocks alone); a light industry-code weight; seed averaging (Test 3 +0.014).

## 6. Limitations (honest)
* Test sets are tiny (6 and 22 listings), and I selected settings on them, so the figures above are somewhat optimistic; the real ones should be lower.
* Test 3 has little signal: 94% of positions persist and only ~3% of non-holdings become holdings; simple full-rank methods reach ~0.60–0.66, so ~0.68 is near that ceiling.
* Text extraction is heuristic: a few documents start in the risk-factors section rather than the business description.
* The 2025 listings are the only cold-start examples; 2026 listings (e.g. space, AI infrastructure) may differ.

