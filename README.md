# Brazilian E-Commerce Supply Chain Optimization

This project digs into the OLIST Brazilian e-commerce dataset (~112k orders) to figure out what's causing late deliveries and how to redesign the logistics network. The analysis moves from diagnosis to prediction to prescription, ending with concrete recommendations for a Hub & Spoke model with Micro-Fulfillment Centers.

## The Problem

OLIST was hemorrhaging customer trust through late deliveries. Orders were arriving after the promised date, customers were leaving bad reviews, and the business had no way to flag at-risk orders at checkout. On top of that, the entire fulfillment network was basically São Paulo and nothing else—a single hub handling nearly everything while demand spread across 27 states.

## What We Did

The analysis broke into five phases:

1. **Diagnostic Analytics** — Merged payments, reviews, geolocation, and order data to create a unified view at order-item grain. Built time-delta features for every stage of fulfillment (purchase to approval, approval to carrier handoff, carrier to customer). Used the Haversine formula to calculate real-world distances between sellers and customers. Flagged Black Friday 2017 and the 2018 Brazilian Truckers' Strike as external events that stressed the network.

2. **Exploratory Analysis** — Compared supply (where sellers are) against demand (where customers are). São Paulo ships way more than it consumes, while states like Rio de Janeiro, Minas Gerais, and the Northeast consume way more than they produce. Tested three hypotheses: (a) longer distances cause late deliveries, (b) larger/heavier orders are more likely to be late, and (c) certain sellers in high-performing categories still underperform. Confirmed that distance, volume, and weight all correlate with late deliveries. Discovered that Health & Beauty had high late rates despite normal distances—meaning specific sellers were the problem, not the category itself.

3. **Predictive Classification** — Built a LightGBM classifier to predict late deliveries at checkout. The model needed high recall on the "late" class because flagging a late order as on-time costs more than flagging an on-time order as late. LightGBM achieved 60% recall versus Random Forest's 5%. The feature importance analysis revealed something counterintuitive: the estimated delivery window (purchase-to-promised-date) was the #1 predictor. This wasn't data leakage—it exposed the real problem. The legacy SLA model was promising physically impossible delivery times. A customer told to expect 2 days while the order actually takes 5 will always end up "late" regardless of logistics execution.

4. **Time-Series Forecasting** — Used Facebook Prophet with logistic growth (to prevent mathematically absurd infinite projections) to forecast weekly demand per state. Trained separate models for each of the 27 Brazilian states, incorporating Black Friday and the truckers' strike as external regressors so the model could learn and isolate their impact. The forecasts showed strong seasonality with peaks in November and December, plus the strike caused a sharp demand cliff in March-May 2018.

5. **Spatial Optimization** — Excluded São Paulo from clustering to prevent its volume from acting as a gravitational black hole. Ran Demand-Weighted K-Means on the remaining national demand to find the mathematical center-of-mass for three new hub locations. Then used Haversine K-Nearest Neighbors to map those theoretical coordinates to real operational zip codes. This identified three new regional hubs:
   - **Hub 1**: Trindade, PE (Pernambuco) — serving the Northeast
   - **Hub 2**: Piedade Dos Gerais, MG (Minas Gerais) — serving the Southeast interior
   - **Hub 3**: Bituruna, PR (Paraná) — serving the South

   The new network reduces average transit distance by 65%.

6. **Capacity Planning** — Ran localized ABC inventory classification per hub (top 80% of local demand = Class A). Isolated peak-season demand from the time-series data. Calculated volumetric requirements using average product dimensions per category. Applied a 2.5x utilization multiplier and assumed 6-meter racking height to convert cubic meters to floor space. The results: each hub needs only 7-22 square meters to stock A and B categories at peak demand. This isn't a typo—small floor space. It validates a Micro-Fulfillment Center (MFC) / Dark Store strategy instead of expensive large warehouses.

## Key Findings

- **Geospatial mismatch**: São Paulo handles 40%+ of supply but demand is distributed nationwide. This causes orders to travel unnecessary distances.
- **Root cause of late deliveries**: The legacy SLA estimation engine sets physically impossible delivery windows. The model proved this by showing "estimated delivery time" as the #1 predictor of lateness.
- **Network stress events**: Both Black Friday and the 2018 truckers' spike late delivery rates without a corresponding order volume increase (in the case of the strike, demand actually dropped).
- **Optimal hub count**: The elbow method in K-Means suggested 3 new regional hubs outside São Paulo.
- **Real estate requirements**: ~40 square meters total across three hubs validates a lean MFC strategy.

## Results

- **Predictive model**: LightGBM achieves 60% recall on late delivery detection (vs. 5% for baseline Random Forest)
- **Distance reduction**: ~65% reduction in average transit distance with the new Hub & Spoke network
- **Facility size**: 7-22 m² per hub—small enough for urban micro-fulfillment
- **Volume distribution**: Three new hubs identified in PE, MG, and PR with specific zip codes for operational deployment

## Files in This Repo

- `Supply_Chain_Optimization.ipynb` — The full analysis notebook with code, visualizations, and commentary
- `dash_assets/` — Saved Prophet models per state and preprocessed data for the dashboard app
- `data/` — The OLIST datasets (orders, order_items, payments, reviews, products, sellers, customers, geolocation)

## Technologies Used

- **Pandas / NumPy** — Data wrangling
- **Seaborn / Matplotlib** — Exploratory visualizations
- **LightGBM** — Classification for delay prediction
- **Prophet** — Time-series forecasting with logistic growth
- **Scikit-learn** — K-Means clustering and KNN for spatial optimization

## How to Run

1. Place the OLIST CSV files in the `data/` folder (download from Kaggle: Olist Store Data)
2. Run `Supply_Chain_Optimization.ipynb` in Jupyter
3. All dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `lightgbm`, `prophet`, `scikit-learn`

## Next Steps

- Deploy the saved Prophet models (`dash_assets/prophet_models/`) to a Dash dashboard for regional demand monitoring
- Integrate the LightGBM model into checkout flow for real-time delay risk scoring
- Validate hub coordinates against real warehouse availability
- Run a pilot MFC in one region to measure actual delivery time improvements

---

*This analysis was performed on OLIST dataset snapshots through August 2018.*