# Bank Customer Churn Prediction & Risk Scoring

## Files
- `Research_Project_Report.docx` — detailed project report.
- `Executive_Summary.docx` — stakeholder summary.
- `app.py` — Streamlit dashboard with risk calculator, portfolio analytics and what-if simulator.
- `churn_model.pkl` — fitted Random Forest pipeline.
- `European_Bank.csv` — supplied dataset copy.
- `customer_churn_risk_scores.csv` — model scores for the supplied customers (CustomerId, probability, risk band).
- `model_comparison.csv` — holdout evaluation metrics.
- `feature_importance.csv` — holdout permutation importance.
- `requirements.txt` — Python dependencies.

## Run locally
1. Extract the ZIP file.
2. Open a terminal in this folder.
3. Create/activate a Python 3.10+ environment.
4. Install dependencies: `pip install -r requirements.txt`
5. Start the dashboard: `streamlit run app.py`

## Model specification
- Target: `Exited` (1 = churned, 0 = retained).
- Excluded from predictors: `CustomerId`, `Surname`, `Year` (constant at 2025).
- Feature engineering: BalanceSalaryRatio, ProductDensity, EngagementProductInteraction, AgeTenureInteraction.
- Split: stratified 80/20, random_state=42.
- Selected model: Random Forest, 400 trees, min_samples_leaf=5, class_weight=balanced_subsample.
- Reported metrics: held-out test data, probability threshold 0.50.
- Risk bands: Low <0.20; Medium 0.20–<0.50; High >=0.50 (illustrative, not calibrated business thresholds).

## Important limitations
The supplied file does not specify a forward prediction horizon, and the test split is random rather than time-based. Validate temporal performance, probability calibration, subgroup fairness and business thresholds before deployment. Treat outputs as decision support with human oversight, not as a basis for denying or restricting customer services. Review the use of age, gender and geography with legal/compliance teams.
