# 🌾 SaakhScore (साख स्कोर)
**Neural Storm 2026 (JNTUH) · Track: Human Impact · PS HI-04 Alternative Credit Scoring for the Unbanked**
**Live demo:** https://saakhscore.streamlit.app

## 1. Problem statement
Millions of gig, farm and informal workers have no CIBIL history, so banks say no or push them to moneylenders. SaakhScore builds a 300–900 credit score from everyday alternative data (utility-bill regularity, mobile recharge pattern, UPI inflow regularity, SHG/savings months, work days, income stability), explains it in plain Hindi/English, checks it for fairness, and suggests a safe loan limit for a human lender.

## 2. Team
**Code Crusaders** (solo) — Mohit Katara

## 3. Tech stack
Python · LightGBM · scikit-learn (isotonic calibration) · SHAP · Fairlearn · Streamlit · pandas/numpy

## 4. Setup
```bash
pip install -r requirements.txt
python src/train.py        # generates synthetic data, trains, writes reports/metrics.json
streamlit run app.py
```
Fixed seed (42), so results are reproducible.

## 5. AI tools used
Claude (Anthropic) assisted with code scaffolding, README and Hindi phrasing. All outputs were run, tested and reviewed by the Me.

## How it works
- **Data:** `src/generate_data.py` simulates 8,000 applicants from a latent "reliability" variable. Mild bias is injected on purpose (women and rural applicants have a thinner digital footprint and a small historical default penalty) so fairness mitigation has something to fix.
- **Model:** LightGBM, calibrated probability of default → score (600 pts at 3:1 odds, 50 pts per doubling).
- **Explainability:** SHAP top-3 factors turned into plain sentences (`src/scoring.py`).
- **Loan advice:** limit = monthly income × multiplier by risk band (4x / 2.5x / 1x / 0).
- **Fairness:** demographic-parity and equalized-odds differences by gender, region, occupation (Fairlearn). Mitigation: `ThresholdOptimizer` (demographic parity) on gender. See `reports/metrics.json` and the Lender tab.

## Limitations & ethics (please read)
- All data is **synthetic**; no real personal data is used. The model largely learns the generator's rules, so metrics show the pipeline works, **not** real-world accuracy.
- Mitigation was applied to gender only; region/occupation gaps are reported, not hidden. Fairness metrics can trade off against accuracy.
- Intended as decision *support* for a human lender, with consent-based data. Not an automatic approve/decline system.
