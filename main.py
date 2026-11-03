import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report
from prophet import Prophet
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import os
import joblib
import json
from prophet.serialize import model_to_json

def load_data(folder_path):
    geo_df = pd.read_csv(folder_path + 'olist_geolocation_dataset.csv')
    geo_clean = geo_df.groupby('geolocation_zip_code_prefix').agg({'geolocation_lat': 'mean','geolocation_lng': 'mean',  'geolocation_city': 'first',  'geolocation_state': 'first'}).reset_index()
    reviews_df = pd.read_csv(folder_path + 'olist_order_reviews_dataset.csv', usecols=['order_id', 'review_score'])
    reviews_clean = reviews_df.groupby('order_id')['review_score'].mean().reset_index()
    payments_df = pd.read_csv(folder_path + 'olist_order_payments_dataset.csv')
    payments_clean = payments_df.groupby('order_id').agg({'payment_value': 'sum','payment_installments': 'max' }).reset_index()
    products_df = pd.read_csv(folder_path + 'olist_products_dataset.csv')
    translation_df = pd.read_csv(folder_path + 'product_category_name_translation.csv')
    products_clean = products_df.merge(translation_df, on='product_category_name', how='left')
    products_clean.drop(columns=['product_category_name'], inplace=True)
    products_clean.rename(columns={'product_category_name_english': 'product_category_name'}, inplace=True)
    orders_df = pd.read_csv(folder_path + 'olist_orders_dataset.csv')
    order_items_df = pd.read_csv(folder_path + 'olist_order_items_dataset.csv')
    sellers_df = pd.read_csv(folder_path + 'olist_sellers_dataset.csv')
    customers_df = pd.read_csv(folder_path + 'olist_customers_dataset.csv')
    main_df = order_items_df.merge(orders_df, on='order_id', how='left')
    main_df = main_df.merge(products_clean, on='product_id', how='left')
    main_df = main_df.merge(sellers_df, on='seller_id', how='left')
    main_df = main_df.merge(customers_df, on='customer_id', how='left')
    main_df = main_df.merge(reviews_clean, on='order_id', how='left')
    main_df = main_df.merge(payments_clean, on='order_id', how='left')
    main_df = main_df.merge(geo_clean, left_on='customer_zip_code_prefix', right_on='geolocation_zip_code_prefix',how='left')
    main_df.rename(columns={ 'geolocation_lat': 'customer_lat', 'geolocation_lng': 'customer_lng','geolocation_city': 'customer_city', 'geolocation_state': 'customer_state'}, inplace=True)
    main_df.drop(columns=['geolocation_zip_code_prefix'], inplace=True)
    main_df = main_df.merge(geo_clean, left_on='seller_zip_code_prefix',right_on='geolocation_zip_code_prefix', how='left')
    main_df.rename(columns={'geolocation_lat': 'seller_lat','geolocation_lng': 'seller_lng', 'geolocation_city': 'seller_city', 'geolocation_state': 'seller_state'}, inplace=True)
    main_df.drop(columns=['geolocation_zip_code_prefix'], inplace=True)


    # our analysis focuses on delivery and storage needs, dropping rows where order status is not delivered
    main_df = main_df[main_df['order_status'] == 'delivered'].copy()
    return main_df




def calculate_haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371
    return c * r



def preprocess_data(main_df):
    # make sure dates are in datetime format
    main_df['order_purchase_timestamp'] = pd.to_datetime(main_df['order_purchase_timestamp'])
    main_df['order_approved_at'] = pd.to_datetime(main_df['order_approved_at'])
    main_df['order_delivered_carrier_date'] = pd.to_datetime(main_df['order_delivered_carrier_date'])
    main_df['order_delivered_customer_date'] = pd.to_datetime(main_df['order_delivered_customer_date'])
    main_df['order_estimated_delivery_date'] = pd.to_datetime(main_df['order_estimated_delivery_date'])
    main_df['shipping_limit_date'] = pd.to_datetime(main_df['shipping_limit_date'])

    '''
    new features:
    delay between purchase and approval.
    delay between approval and delivery to carrier.
    delay between delivery to carrier and delivery to customer.
    delay between purchase and estimated delivery.
    delay between purchase and actual delivery.

    all in days, and can be negative if delivered early.

    boolean feature is_late_delivery = actual delivery date > estimated delivery date
    '''
    main_df['delay_purchase_approval'] = (main_df['order_approved_at'] - main_df[
        'order_purchase_timestamp']).dt.total_seconds() / 86400
    main_df['delay_approval_delivery_carrier'] = (main_df['order_delivered_carrier_date'] - main_df[
        'order_approved_at']).dt.total_seconds() / 86400
    main_df['delay_delivery_carrier_customer'] = (main_df['order_delivered_customer_date'] - main_df[
        'order_delivered_carrier_date']).dt.total_seconds() / 86400
    main_df['delay_purchase_estimated_delivery'] = (main_df['order_estimated_delivery_date'] - main_df[
        'order_purchase_timestamp']).dt.total_seconds() / 86400
    main_df['delay_purchase_actual_delivery'] = (main_df['order_delivered_customer_date'] - main_df[
        'order_purchase_timestamp']).dt.total_seconds() / 86400
    main_df['is_late_delivery'] = main_df['order_delivered_customer_date'] > main_df['order_estimated_delivery_date']

    main_df['distance_seller_customer_km'] = calculate_haversine_distance(main_df['seller_lat'], main_df['seller_lng'], main_df['customer_lat'], main_df['customer_lng'])

    main_df = main_df.loc[:, ~main_df.columns.duplicated()].copy()
    main_df = main_df.drop(columns=['product_name_lenght', 'product_description_lenght', 'product_photos_qty'], errors='ignore')

    main_df['product_category_name'] = main_df['product_category_name'].fillna('unknown')

    dim_cols = ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm']
    for col in dim_cols:
        main_df[col] = main_df.groupby('product_category_name')[col].transform(lambda x: x.fillna(x.mean()))
        main_df[col] = main_df[col].fillna(main_df[col].mean())

    main_df['review_score'] = main_df['review_score'].fillna(main_df['review_score'].median())

    for entity in ['customer', 'seller']:
        for coord in ['lat', 'lng']:
            col = f'{entity}_{coord}'
            main_df[col] = main_df.groupby(f'{entity}_zip_code_prefix')[col].transform(lambda x: x.fillna(x.mean()))
            main_df[col] = main_df.groupby(f'{entity}_state')[col].transform(lambda x: x.fillna(x.mean()))
            main_df[col] = main_df[col].fillna(main_df[col].mean())

    main_df['distance_seller_customer_km'] = calculate_haversine_distance(
        main_df['seller_lat'], main_df['seller_lng'],
        main_df['customer_lat'], main_df['customer_lng']
    )
    main_df = main_df.dropna()
    main_df['product_volume_cm3'] = main_df['product_length_cm'] * main_df['product_width_cm'] * main_df['product_height_cm']
    #incomplete end of Q3 ,drop
    main_df = main_df[main_df['order_purchase_timestamp'] < '2018-09-01'].copy()

    # black Friday in 2017 was Nov 24  flag the entire high-stress week.
    bf_start = pd.to_datetime('2017-11-20')
    bf_end = pd.to_datetime('2017-11-26')
    main_df['is_black_friday'] = main_df['order_purchase_timestamp'].between(bf_start, bf_end).astype(int)

    # capturing the postal strike (late Feb/March 2018) and the historic trucker strike (May 2018)
    strike_1_start = pd.to_datetime('2018-02-15')
    strike_1_end = pd.to_datetime('2018-03-31')
    strike_2_start = pd.to_datetime('2018-05-15')
    strike_2_end = pd.to_datetime('2018-06-10')

    main_df['is_national_strike'] = (main_df['order_purchase_timestamp'].between(strike_1_start, strike_1_end) | main_df['order_purchase_timestamp'].between(strike_2_start, strike_2_end)).astype(int)
    main_df['purchase_month'] = main_df['order_purchase_timestamp'].dt.month
    main_df['purchase_day_of_week'] = main_df['order_purchase_timestamp'].dt.dayofweek

    # late delivery rate for each seller
    main_df = main_df.sort_values('order_purchase_timestamp')
    #expanding mean
    main_df['seller_historical_late_rate'] = main_df.groupby('seller_id')['is_late_delivery'].transform(lambda x: x.expanding().mean().shift())
    # First delivery will be average late rate for a fair starting point
    global_late_rate = main_df['is_late_delivery'].mean()
    main_df['seller_historical_late_rate'] = main_df['seller_historical_late_rate'].fillna(global_late_rate)
    main_df = main_df.sort_index()
    return main_df




#EDA

def EDA(main_df):

    seller_counts = main_df['seller_state'].value_counts().reset_index()
    seller_counts.columns = ['state', 'supply_volume']
    customer_counts = main_df['customer_state'].value_counts().reset_index()
    customer_counts.columns = ['state', 'demand_volume']

    state_mismatch = pd.merge(seller_counts, customer_counts, on='state', how='outer').fillna(0)
    state_mismatch['net_export'] = state_mismatch['supply_volume'] - state_mismatch['demand_volume']
    state_mismatch['total_activity'] = state_mismatch['supply_volume'] + state_mismatch['demand_volume']
    state_mismatch = state_mismatch.sort_values(by='total_activity', ascending=False)
    melted_df = pd.melt(state_mismatch, id_vars='state', value_vars=['supply_volume', 'demand_volume'],var_name='Volume Type', value_name='Total Items')

    plt.figure(figsize=(16, 6))
    sns.set_theme(style="whitegrid")

    ax = sns.barplot(
        data=melted_df,
        x='state',
        y='Total Items',
        hue='Volume Type',
        palette=['#2ca02c', '#1f77b4']
    )

    plt.title('Geospatial Mismatch: Supply vs. Demand by Brazilian State', fontsize=16, fontweight='bold')
    plt.xlabel('State Abbreviation', fontsize=12)
    plt.ylabel('Total Item Count', fontsize=12)
    plt.legend(title='Logistics Direction', labels=['Shipped From (Seller)', 'Shipped To (Customer)'])
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))

    plt.tight_layout()
    plt.show()

    # shows that most of sellers are in SP while customers (except for SP) are more evenly distributed across the country, with some concentration in the Southeast and Northeast regions. This indicates a significant geospatial mismatch where SP acts as a major supply hub while demand is more dispersed, highlighting potential opportunities for logistics optimization and regional warehousing strategies.
    # analyzing weight and dimensions of products by category to identify warehousing needs and delivery challenges


    category_logistics = main_df.groupby('product_category_name').agg({ 'product_volume_cm3': 'sum', 'product_weight_g': 'sum',  'order_item_id': 'count'  }).rename(columns={'order_item_id': 'total_units'}).reset_index()
    top_volume_categories = category_logistics.sort_values(by='product_volume_cm3', ascending=False).head(15).copy()
    top_volume_categories['volume_m3'] = top_volume_categories['product_volume_cm3'] / 1000000
    top_volume_categories['weight_tons'] = top_volume_categories['product_weight_g'] / 1000000

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    sns.set_theme(style="whitegrid")

    # volume chart
    sns.barplot(
        data=top_volume_categories,
        x='volume_m3',
        y='product_category_name',
        ax=axes[0],
        color='#ff7f0e'
    )
    axes[0].set_title('Logistics Footprint: Top 15 Categories by Physical Volume', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Total Required Warehouse Space (Cubic Meters)', fontsize=12)
    axes[0].set_ylabel('Product Category', fontsize=12)

    # heavy chart
    top_weight_categories = top_volume_categories.sort_values(by='weight_tons', ascending=False)
    sns.barplot(
        data=top_weight_categories,
        x='weight_tons',
        y='product_category_name',
        ax=axes[1],
        color='#2ca02c'  # Green for weight
    )
    axes[1].set_title('Logistics Footprint: Corresponding Total Weight', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Total Shipping Weight (Metric Tons)', fontsize=12)
    axes[1].set_ylabel('')

    plt.tight_layout()
    plt.show()

    # plot shows that heaviest and bulkiest categories are not always the same, indicating that some products may require more warehouse space than their weight would suggest, while others may be heavy but compact. This insight can inform decisions on storage solutions, packaging strategies, and transportation methods to optimize logistics efficiency.
    # will continue with more analysis on these categories to check for patterns of rate of late deliveries and distance traveled to identify if certain product types are more prone to logistical challenges.

    top_cats = top_volume_categories['product_category_name'].tolist()
    analysis_df = main_df[main_df['product_category_name'].isin(top_cats)].copy()
    late_rates = analysis_df.groupby('product_category_name')['is_late_delivery'].mean().reset_index()
    late_rates['late_rate_pct'] = late_rates['is_late_delivery'] * 100
    late_rates = late_rates.sort_values(by='late_rate_pct', ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    sns.set_theme(style="whitegrid")

    # does Volume drive Freight Cost?
    #adding a regression line to show the trend.
    sns.regplot(
        data=analysis_df,
        x='product_volume_cm3',
        y='freight_value',
        scatter_kws={'alpha': 0.1, 'color': '#1f77b4'},
        line_kws={'color': '#d62728', 'linewidth': 2},
        ax=axes[0]
    )
    axes[0].set_title('Correlation: Physical Volume vs. Freight Cost', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Product Volume (cm³)', fontsize=12)
    axes[0].set_ylabel('Freight Value (BRL)', fontsize=12)

    #late rates by heavy objects
    sns.barplot(
        data=late_rates,
        x='late_rate_pct',
        y='product_category_name',
        ax=axes[1],
        palette='Reds_r'  # high delay red
    )
    axes[1].set_title('Failure Rate: % of Late Deliveries by Category', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Late Delivery Rate (%)', fontsize=12)
    axes[1].set_ylabel('')

    plt.tight_layout()
    plt.show()

    # slight positive correlation between volume and freight cost, but with significant variance indicating that other factors (like distance, weight, and carrier) also play a major role in determining freight costs. The late delivery rates vary significantly across categories with the highest category being beauty? but why? can be many factors and I have some hypotheses to check before concluding.
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    sns.set_theme(style="whitegrid")

    # //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    # HYPOTHESIS 1: Is it just a distance coincidence?
    #maybe beauty products sellers and customers are far away from each other? naive assumption but worth checking
    #\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
    sns.boxplot(
        data=analysis_df,
        x='distance_seller_customer_km',
        y='product_category_name',
        ax=axes[0],
        showfliers=False,  # Hide massive outliers to see the medians clearly
        order=late_rates['product_category_name'],  # Ordered by late rate (worst at top)
        palette='vlag'
    )
    axes[0].set_title('Hypothesis 1: Are they just shipped farther?', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Distance (km)')
    axes[0].set_ylabel('')

    #no not really

    # /////////////////////////////////////////////////////////////////////////////////////////////////////
    # HYPOTHESIS 2: Does Volume, Weight, or Distance drive delays?
    # calculate how much HIGHER these metrics are for late orders vs on time orders
    #\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
    median_comparison = main_df.groupby('is_late_delivery')[
        ['distance_seller_customer_km', 'product_volume_cm3', 'product_weight_g']].median().T
    median_comparison.columns = ['On Time', 'Late']

    median_comparison['% Increase when Late'] = ((median_comparison['Late'] - median_comparison['On Time']) / median_comparison['On Time']) * 100

    sns.barplot(
        x=median_comparison.index,
        y=median_comparison['% Increase when Late'],
        ax=axes[1],
        palette='magma'
    )
    axes[1].set_title('Hypothesis 2: What makes an order late?', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('% Higher in Late Orders')
    axes[1].set_xticklabels(['Distance (km)', 'Volume (cm³)', 'Weight (g)'])

    #///////////////////////////////////////////////////////////////////////////////////
    # HYPOTHESIS 3: seller pattern in health & beauty
    # are all sellers in health & beauty on average late or just a few of them?
    # ---------------------------------------------------------
    hb_df = main_df[main_df['product_category_name'] == 'health_beauty']

    hb_sellers = hb_df.groupby('seller_id').agg(total_orders=('order_item_id', 'count'), late_orders=('is_late_delivery', 'sum'))
    hb_sellers['late_rate'] = (hb_sellers['late_orders'] / hb_sellers['total_orders']) * 100
    hb_sellers = hb_sellers[hb_sellers['total_orders'] >= 15]

    sns.scatterplot(
        data=hb_sellers,
        x='total_orders',
        y='late_rate',
        alpha=0.7,
        color='red',
        edgecolor='black',
        ax=axes[2]
    )
    axes[2].set_title('Hypothesis 3: "Bad Actors" in Health & Beauty', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Total Orders Handled by Seller')
    axes[2].set_ylabel('Seller Late Rate (%)')

    category_avg = hb_df['is_late_delivery'].mean() * 100
    axes[2].axhline(category_avg, color='black', linestyle='--', label=f'Category Avg ({category_avg:.1f}%)')
    axes[2].legend()

    plt.tight_layout()
    plt.show()

    '''
    we can conclude that distance is by far the biggest driver of late deliveries
    and beauty are not just coincidentally just farthest from the seller but the sellers if these products tend to be Late much more than usual
    so distance, weight and  volume alone wont show the whole picture, I need a data feature to indicate seller performance history and reliability, which is not in the dataset but I can create a proxy for it by calculating each seller's historical late delivery rate and using that as a feature in future predictive models. This would help capture the "bad actor" effect we see in the health & beauty category and potentially improve our ability to predict late deliveries across all categories.
    '''

    time_df = main_df.set_index('order_purchase_timestamp').sort_index()
    weekly_stats = time_df.resample('W').agg(total_orders=('order_item_id', 'count'), late_rate=('is_late_delivery', 'mean')).reset_index()
    weekly_stats['late_rate'] = weekly_stats['late_rate'] * 100

    # 3. Build the Dual Time-Series Visualization
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    sns.set_theme(style="whitegrid")

    # Order Volume
    sns.lineplot(
        data=weekly_stats,
        x='order_purchase_timestamp',
        y='total_orders',
        ax=axes[0],
        color='#1f77b4',
        linewidth=2
    )
    axes[0].set_title('Macro-Trend & Seasonality: Weekly Order Volume', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Total Items Sold', fontsize=12)

    #Failure Rate
    sns.lineplot(
        data=weekly_stats,
        x='order_purchase_timestamp',
        y='late_rate',
        ax=axes[1],
        color='#d62728',
        linewidth=2
    )
    axes[1].set_title('Network Stress: Weekly Late Delivery Rate (%)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Order Purchase Date', fontsize=12)
    axes[1].set_ylabel('Late Delivery Rate (%)', fontsize=12)
    global_avg_late = main_df['is_late_delivery'].mean() * 100
    axes[1].axhline(global_avg_late, color='black', linestyle='--', label=f'Global Avg ({global_avg_late:.1f}%)')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    '''
    looking at the time-series trends, visible seasonality with peaks in order volume around November (Black Friday) and December (Holiday Shopping), which is expected. However, the late delivery rate also spikes during these high-demand periods, indicating that the logistics network struggles to keep up with the surge in orders. This suggests that during peak seasons, there may be a need for additional resources, better forecasting, or strategic partnerships to handle the increased load and mitigate delays.
    but an unexplained bigger spike in late deliveries in march to april  2018 which is not explained by a surge in order volume,
    this probably could be due to external factors such as a major disruption in the logistics network (e.g., strikes, natural disasters, or carrier issues) or a change in the marketplace dynamics (e.g., a large seller with poor performance entering the market). search data suggests that there was a major truck drivers strike in Brazil in March 2018 that severely disrupted supply chains across the country, which could explain the spike in late deliveries during that period. This highlights the vulnerability of the logistics network to external shocks and the importance of building resilience through diversified carrier partnerships and contingency planning.
    finally a decline in both delivery volume and order volume in last part of Q3 and no orders in Q4 of 2018, probably a dataset cutoff, need to cut end of q3 out to avoid skewing the analysis of trends and seasonality, as the missing data in Q4 would create an artificial drop that does not reflect actual market conditions.
    '''



def forest_models_data_prep(main_df):

    leaky_columns = [
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'delay_purchase_approval',
        'delay_approval_delivery_carrier',
        'delay_delivery_carrier_customer',
        'delay_purchase_actual_delivery',
        'review_score',
        'customer_city',
        'seller_city',
        'customer_zip_code_prefix',
        'seller_zip_code_prefix'
    ]
    ml_df = main_df.drop(columns=leaky_columns)

    id_date_columns = [
        'order_id', 'order_item_id', 'customer_id', 'seller_id', 'product_id',
        'customer_unique_id', 'order_status', 'shipping_limit_date', 'order_purchase_timestamp',
        'order_estimated_delivery_date'
    ]
    ml_df = ml_df.drop(columns=id_date_columns, errors='ignore')
    ml_df['is_late_delivery'] = ml_df['is_late_delivery'].astype(int)
    X = ml_df.drop(columns=['is_late_delivery'])
    y = ml_df['is_late_delivery']

    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    X_rf = X.copy()
    for col in categorical_cols:
        X_rf[col] = X_rf[col].astype('category').cat.codes
        X[col] = X[col].astype('category')
    split_index = int(len(X) * 0.8)
    X_train_rf, X_test_rf = X_rf.iloc[:split_index], X_rf.iloc[split_index:]
    X_train_lgb, X_test_lgb = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    return X_train_rf, X_test_rf, X_train_lgb, X_test_lgb, y_train, y_test, categorical_cols,X,y




def train_random_forest(X_train_rf, y_train, X_test_rf, y_test):

    print("Training Random Forest Baseline...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_rf, y_train)
    rf_pred = rf_model.predict(X_test_rf)

    print("\n--- Random Forest Baseline Results ---")
    print(classification_report(y_test, rf_pred))


def train_lightgbm(X, X_train, y_train, X_test, y_test, categorical_cols):
    # 3. Retrain using Scikit-Learn's native LightGBM clone
    print("Training Purified Scikit-Learn HGB Model...")

    # Initialize the model
    # max_iter replaces n_estimators, categorical_features defined here
    sklearn_model_clean = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        class_weight='balanced',
        random_state=42,
        categorical_features=categorical_cols
    )

    # Fit the model (No need to pass categorical_features here anymore)
    sklearn_model_clean.fit(X_train, y_train)

    # Predict and evaluate
    clean_pred = sklearn_model_clean.predict(X_test)
    print("\n--- Scikit-Learn Results ---")
    print(classification_report(y_test, clean_pred))

    # Calculate Feature Importance using Permutation
    print("Calculating feature importance (this may take a moment)...")
    perm_importance = permutation_importance(
        sklearn_model_clean, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
    )

    # Format exactly as the Dash app expects it
    importance_gain_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance (Gain)': perm_importance.importances_mean
    })

    importance_gain_df = importance_gain_df.sort_values(by='Importance (Gain)', ascending=False).head(15)

    plt.figure(figsize=(12, 8))
    sns.set_theme(style="whitegrid")
    sns.barplot(data=importance_gain_df, x='Importance (Gain)', y='Feature', palette='magma')

    plt.title('True Predictive Power: Feature Importance by Gain', fontsize=16, fontweight='bold')
    plt.xlabel('Information Gain', fontsize=12)
    plt.ylabel('Engineered Feature', fontsize=12)
    plt.tight_layout()
    plt.show()

    return sklearn_model_clean, importance_gain_df
# ==========================================
# TIME-SERIES AGGREGATION FOR FORECASTING
# ==========================================
def prepare_time_series_data(main_df):
    print("Aggregating data from Order-Grain to Time-Series Grain...")

    ts_base = main_df[['order_purchase_timestamp','customer_state','order_item_id','is_black_friday','is_national_strike']].copy()
    ts_base.set_index('order_purchase_timestamp', inplace=True)

    ts_df = ts_base.groupby('customer_state').resample('W-MON').agg( total_volume=('order_item_id', 'count'),

        #flag whole week
        is_black_friday=('is_black_friday', 'max'),
        is_national_strike=('is_national_strike', 'max')
    ).reset_index()

    ts_df['is_black_friday'] = ts_df['is_black_friday'].fillna(0).astype(int)
    ts_df['is_national_strike'] = ts_df['is_national_strike'].fillna(0).astype(int)
    ts_df.rename(columns={ 'order_purchase_timestamp': 'ds','total_volume': 'y'}, inplace=True)
    ts_df = ts_df.sort_values(by=['customer_state', 'ds']).reset_index(drop=True)
    return ts_df

#
# print("Initializing Time-Series Forecasting Engine...")
#
# # 1. Create a list to hold the predictions for all 27 states
# all_forecasts = []
#
# # Get a list of all unique states
# states = ts_df['customer_state'].unique()
#
# # 2. The Training Loop
# for state in states:
#     # Isolate the data for just this state
#     state_data = ts_df[ts_df['customer_state'] == state].copy()
#
#     # Initialize Prophet
#     # We turn on yearly seasonality, but turn off daily/weekly since our data is aggregated to the weekly level
#     m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
#
#     # TELL PROPHET ABOUT OUR FLAGS (This is crucial!)
#     m.add_regressor('is_black_friday')
#     m.add_regressor('is_national_strike')
#
#     # Train the model on the state's historical data
#     m.fit(state_data)
#
#     # 3. Create the "Future" Dataframe (Predicting the next 12 weeks / ~3 months)
#     future = m.make_future_dataframe(periods=12, freq='W-MON')
#
#     # 4. The "Future Knowledge" Flex
#     # Prophet requires us to tell it what the regressors will be in the future.
#     # - Strikes: We assume no unexpected national strikes in the next 12 weeks (set to 0).
#     future['is_national_strike'] = 0
#
#     # - Black Friday: We mathematically KNOW Black Friday 2018 is November 23rd.
#     # We flag the week of Nov 19 - Nov 25 in our future dataframe.
#     bf_2018_start = pd.to_datetime('2018-11-19')
#     bf_2018_end = pd.to_datetime('2018-11-25')
#     future['is_black_friday'] = future['ds'].apply(
#         lambda x: 1 if bf_2018_start <= x <= bf_2018_end else 0
#     )
#
#     # 5. Generate the Forecast
#     forecast = m.predict(future)
#
#     # Tag the forecast with the state name so we don't lose track of it
#     forecast['customer_state'] = state
#
#     # Save it to our master list
#     all_forecasts.append(forecast)
#
# # Combine all 27 forecasts into one massive Master Dataframe
# master_forecast_df = pd.concat(all_forecasts, ignore_index=True)
#
# print(f"Forecasting Complete! Master Forecast Shape: {master_forecast_df.shape}")
#
# print("Generating Visualizations for São Paulo (SP)...")
#
# # 1. Isolate São Paulo Data
# sp_data = ts_df[ts_df['customer_state'] == 'SP'].copy()
#
# # 2. Initialize and Train the Specific Model
# m_sp = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
# m_sp.add_regressor('is_black_friday')
# m_sp.add_regressor('is_national_strike')
# m_sp.fit(sp_data)
#
# # 3. Create the Future Dataframe (Next 12 Weeks)
# future_sp = m_sp.make_future_dataframe(periods=12, freq='W-MON')
# future_sp['is_national_strike'] = 0
#
# # Flag Black Friday 2018
# bf_2018_start = pd.to_datetime('2018-11-19')
# bf_2018_end = pd.to_datetime('2018-11-25')
# future_sp['is_black_friday'] = future_sp['ds'].apply(
#     lambda x: 1 if bf_2018_start <= x <= bf_2018_end else 0
# )
#
# # 4. Generate the Forecast
# forecast_sp = m_sp.predict(future_sp)
#
# # ==========================================
# # 5. VISUALIZATION 1: The Master Forecast
# # ==========================================
# fig1 = m_sp.plot(forecast_sp, figsize=(10, 6))
# plt.title('São Paulo (SP) Demand Forecast: 12-Week Projection', fontsize=14, fontweight='bold')
# plt.xlabel('Date')
# plt.ylabel('Weekly Order Volume')
# plt.show()
#
# # ==========================================
# # 6. VISUALIZATION 2: The Component Breakdown
# # ==========================================
# # This is the chart that proves you understand the underlying math
# fig2 = m_sp.plot_components(forecast_sp, figsize=(10, 8))
# plt.show()

#not a bad start but the model is not capturing the black friday spikes well and has negative orders, lastly the drop off at end of august in the dataset did hurt the model need to fix these asap


#FINAL MODEL



print("Initializing the Champion Forecasting Engine for ALL States...")

def train_prophet_models(ts_df):
    # trim the data cut off
    clean_ts_df = ts_df[ts_df['ds'] < '2018-08-25'].copy()
    holidays = clean_ts_df[clean_ts_df['is_black_friday'] == 1][['ds']].copy()
    holidays['holiday'] = 'black_friday'

    all_forecasts = []
    trained_models = {}
    states = clean_ts_df['customer_state'].unique()

    for state in states:
        state_data = clean_ts_df[clean_ts_df['customer_state'] == state].copy()

        max_historical_volume = state_data['y'].max()
        dynamic_cap = (max_historical_volume * 2) + 50
        state_data['floor'] = 0
        state_data['cap'] = dynamic_cap
        m = Prophet(growth='logistic', yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                    changepoint_range=0.95, changepoint_prior_scale=0.3, holidays=holidays, holidays_prior_scale=50.0)
        m.add_regressor('is_national_strike', prior_scale=50.0, standardize=False, mode='multiplicative')
        m.fit(state_data)
        trained_models[state] = m

        future = m.make_future_dataframe(periods=23, freq='W-MON')
        future['floor'] = 0
        future['cap'] = dynamic_cap
        future['is_national_strike'] = 0

        bf_2018_start = pd.to_datetime('2018-11-19')
        bf_2018_end = pd.to_datetime('2018-11-25')
        future['is_black_friday'] = future['ds'].apply(lambda x: 1 if bf_2018_start <= x <= bf_2018_end else 0)

        forecast = m.predict(future)
        forecast['customer_state'] = state
        all_forecasts.append(forecast)

    master_forecast_df = pd.concat(all_forecasts, ignore_index=True)

    print("\nGenerating Final Visualizations for the Champion Forecast (SP)...")

    state_to_plot = 'SP'
    sp_model = trained_models[state_to_plot]
    sp_forecast = master_forecast_df[master_forecast_df['customer_state'] == state_to_plot]

    # main forecast
    fig1 = sp_model.plot(sp_forecast, figsize=(12, 6))
    plt.title(f'Champion Forecast ({state_to_plot}): Logistic Growth & Holiday Learning', fontsize=16,
              fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Weekly Order Volume', fontsize=12)
    plt.ylim(bottom=-50)  # Proves it doesn't dive negative
    plt.tight_layout()
    plt.show()

    #component Breakdown
    fig2 = sp_model.plot_components(sp_forecast, figsize=(12, 10))
    plt.tight_layout()
    plt.show()

    return master_forecast_df, trained_models


# now for Clustering to find optimal warehouse locations, using weighted K-Means

#starting with plotting Elbow curve to find optimal K for K-Means clustering on seller locations, weighted by their historical late delivery rates to prioritize reliability in warehouse placement.






print("Phase 4: Prescriptive Analytics - Warehouse Optimization")

# 1. Isolate Expansion Territory (Exclude São Paulo hub)
# 2. Prepare Demand-Weighted Geographic Data
# Instead of clustering 100,000 individual rows, we group by exact coordinates
# and count the volume. This makes the algorithm much faster and smarter.

def prepare_geographic_data(main_df):
    expansion_df = main_df[main_df['customer_state'] != 'SP'].copy()
    geo_demand = expansion_df.groupby(['customer_lat', 'customer_lng']).size().reset_index(name='demand_weight')
    X_coords = geo_demand[['customer_lat', 'customer_lng']]
    weights = geo_demand['demand_weight']
    return expansion_df,geo_demand, X_coords, weights


def plot_elbow_curve(X_coords, weights):
    inertia = []
    K_range = range(1, 8)

    for k in K_range:
        kmeans_test = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_test.fit(X_coords, sample_weight=weights)
        inertia.append(kmeans_test.inertia_)

    plt.figure(figsize=(8, 5))
    sns.set_theme(style="whitegrid")
    plt.plot(K_range, inertia, marker='o', linestyle='--', color='b')
    plt.title('The Elbow Method: Optimal Number of Distribution Hubs', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Warehouses (K)')
    plt.ylabel('Inertia (Geographic Variance)')
    plt.tight_layout()
    plt.show()


def train_weighted_kmeans(expansion_df,geo_demand,X_coords, weights, n_clusters=3):
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    geo_demand['hub_zone'] = kmeans.fit_predict(X_coords, sample_weight=weights)
    hub_centers = kmeans.cluster_centers_
    expansion_df = expansion_df.merge(
        geo_demand[['customer_lat', 'customer_lng', 'hub_zone']],
        on=['customer_lat', 'customer_lng'], how='left'
    )

    return expansion_df,hub_centers



def KNN_address_lookup(expansion_df, hub_centers):
    unique_locations = expansion_df.drop_duplicates(subset=['customer_lat', 'customer_lng']).reset_index(drop=True)

    # coordinates to radians
    X_real_world = np.radians(unique_locations[['customer_lat', 'customer_lng']].values)
    X_centroids = np.radians(hub_centers)

    knn = NearestNeighbors(n_neighbors=1, algorithm='ball_tree', metric='haversine')
    knn.fit(X_real_world)
    distances, indices = knn.kneighbors(X_centroids)

    Warehouses = []
    for i, idx in enumerate(indices):
        real_idx = idx[0]
        closest_loc = unique_locations.iloc[real_idx]

        Warehouses.append({
            'Hub_ID': f"Hub {i + 1}",
            'Mathematical_Lat': round(hub_centers[i][0], 4),
            'Mathematical_Lng': round(hub_centers[i][1], 4),
            'Real_World_State': closest_loc['customer_state'],
            'Real_World_City': str(closest_loc['customer_city']).title(),
            'Target_Zip_Code': str(closest_loc['customer_zip_code_prefix']).zfill(5)
        })

    warehouses_df = pd.DataFrame(Warehouses)
    return warehouses_df


def warehouses_summary_plots(expansion_df,geo_demand,hub_centers,warehouses_df):
    hub_lats = {i: center[0] for i, center in enumerate(hub_centers)}
    hub_lngs = {i: center[1] for i, center in enumerate(hub_centers)}
    expansion_df['new_hub_lat'] = expansion_df['hub_zone'].map(hub_lats)
    expansion_df['new_hub_lng'] = expansion_df['hub_zone'].map(hub_lngs)

    expansion_df['optimized_distance_km'] = calculate_haversine_distance(
        expansion_df['new_hub_lat'], expansion_df['new_hub_lng'],
        expansion_df['customer_lat'], expansion_df['customer_lng']
    )

    impact_stats = expansion_df.groupby('hub_zone').agg(
        Original_Distance_km=('distance_seller_customer_km', 'mean'),
        Optimized_Distance_km=('optimized_distance_km', 'mean')
    ).reset_index()

    zone_names = {0: warehouses_df.iloc[0]['Real_World_State'],
                  1: warehouses_df.iloc[1]['Real_World_State'],
                  2: warehouses_df.iloc[2]['Real_World_State']}
    impact_stats['Region'] = impact_stats['hub_zone'].map(zone_names)

    impact_melted = pd.melt(
        impact_stats, id_vars='Region', value_vars=['Original_Distance_km', 'Optimized_Distance_km'],
        var_name='Logistics Network', value_name='Average Transit Distance (km)'
    )
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    sns.set_theme(style="whitegrid")

    # customer and warehouse map
    sns.scatterplot(
        data=geo_demand, x='customer_lng', y='customer_lat', hue='hub_zone',
        size='demand_weight', sizes=(10, 200), palette='viridis', alpha=0.5, ax=axes[0], legend=False
    )
    axes[0].scatter(
        hub_centers[:, 1], hub_centers[:, 0], color='red', marker='*', s=800, edgecolor='black'
    )
    axes[0].set_title('Demand-Weighted Expansion: 3 New Local Hubs', fontsize=16, fontweight='bold')

    # network improvement bar chart
    sns.barplot(
        data=impact_melted, x='Region', y='Average Transit Distance (km)',
        hue='Logistics Network', palette=['#d62728', '#2ca02c'], ax=axes[1]
    )
    axes[1].set_title('ROI: Reduction in Transit Distance', fontsize=16, fontweight='bold')

    for i, row in impact_stats.iterrows():
        old_dist = row['Original_Distance_km']
        new_dist = row['Optimized_Distance_km']
        reduction = ((old_dist - new_dist) / old_dist) * 100
        axes[1].text(i + 0.2, new_dist + 20, f"-{reduction:.0f}%", color='black', fontweight='bold', fontsize=13)

    plt.tight_layout()
    plt.show()

    print("warehouses zipcodes")
    print(warehouses_df.to_string(index=False))



print("Initiating Phase 5: Dynamic K-Means Inventory & Sizing...")

def calculate_inventory_requirements(main_df, geo_demand, warehouses_df):

    main_df = main_df.merge(geo_demand[['customer_lat', 'customer_lng', 'hub_zone']], on=['customer_lat', 'customer_lng'], how='left')


    zone_to_name = {
        0: f"Hub 1 ({warehouses_df.iloc[0]['Real_World_City']}, {warehouses_df.iloc[0]['Real_World_State']})",
        1: f"Hub 2 ({warehouses_df.iloc[1]['Real_World_City']}, {warehouses_df.iloc[1]['Real_World_State']})",
        2: f"Hub 3 ({warehouses_df.iloc[2]['Real_World_City']}, {warehouses_df.iloc[2]['Real_World_State']})"
    }

    main_df['assigned_hub'] = main_df['hub_zone'].map(zone_to_name)


    #ofc, customers in São Paulo will still be served by the existing central hub, so we fill those NAs with the central hub name
    main_df['assigned_hub'] = main_df['assigned_hub'].fillna('Central CFC (São Paulo, SP)')

    #ABC Classification by Hub
    hub_category_volume = main_df.groupby(['assigned_hub', 'product_category_name']).size().reset_index(name='items_sold')
    hub_category_volume = hub_category_volume.sort_values(by=['assigned_hub', 'items_sold'], ascending=[True, False])
    hub_category_volume['hub_total_sales'] = hub_category_volume.groupby('assigned_hub')['items_sold'].transform('sum')
    hub_category_volume['cumulative_share'] = hub_category_volume.groupby('assigned_hub')['items_sold'].cumsum() / hub_category_volume['hub_total_sales']

    def classify_abc(share):
        if share <= 0.80:
            return 'A'
        elif share <= 0.95:
            return 'B'
        else:
            return 'C'

    hub_category_volume['abc_class'] = hub_category_volume['cumulative_share'].apply(classify_abc)

    #calculate peak demand per category per hub
    main_df['purchase_year_month'] = main_df['order_purchase_timestamp'].dt.to_period('M')
    monthly_peaks = main_df.groupby(
        ['assigned_hub', 'product_category_name', 'purchase_year_month']).size().reset_index(name='monthly_volume')
    peak_demand = monthly_peaks.groupby(['assigned_hub', 'product_category_name'])['monthly_volume'].max().reset_index(
        name='peak_monthly_volume')

    category_dims = main_df.groupby('product_category_name')['product_volume_cm3'].mean().reset_index()
    sizing_df = hub_category_volume.merge(peak_demand, on=['assigned_hub', 'product_category_name'])
    sizing_df = sizing_df.merge(category_dims, on='product_category_name')

    # A or B inventory in the new localized hubs
    local_inventory = sizing_df[(sizing_df['abc_class'].isin(['A', 'B'])) & (sizing_df['assigned_hub'] != 'Central CFC (São Paulo, SP)')].copy()
    local_inventory['required_product_m3'] = (local_inventory['product_volume_cm3'] / 1000000) * local_inventory['peak_monthly_volume']

    #common industry assumptions
    UTILIZATION_MULTIPLIER = 2.5
    RACKING_HEIGHT_M = 6.0

    local_inventory['total_facility_m3'] = local_inventory['required_product_m3'] * UTILIZATION_MULTIPLIER
    local_inventory['required_floor_space_m2'] = local_inventory['total_facility_m3'] / RACKING_HEIGHT_M

    hub_requirements = local_inventory.groupby('assigned_hub').agg(Categories_Stocked=('product_category_name', 'nunique'),Peak_Items_Held=('peak_monthly_volume', 'sum'),
     Required_Floor_Space_m2=('required_floor_space_m2', 'sum')).reset_index()

    hub_requirements['Required_Floor_Space_m2'] = hub_requirements['Required_Floor_Space_m2'].apply(
        lambda x: f"{x:,.1f} sq meters")

    print('required floor space for local hubs to stock their A and B categories at peak demand:')
    print(hub_requirements.to_string(index=False))

    return hub_requirements, sizing_df


def export_dashboard_artifacts(main_df, importance_gain_df, lgb_model_clean,
                               master_forecast_df, trained_models,
                               geo_demand, warehouses_df, sizing_df):
    print("\n>>> Exporting Lightweight Artifacts for Dash Production...")
    export_dir = 'dash_assets/'
    if not os.path.exists(export_dir):
        os.makedirs(export_dir)

    # ==========================================
    # THE FIX: Pre-aggregate the Tab 2 Line Chart Data
    # ==========================================
    # We group by Category and Month to get the exact points for the Dash line chart
    main_df['purchase_year_month_str'] = main_df['order_purchase_timestamp'].dt.strftime('%Y-%m')

    category_trend_df = main_df.groupby(['product_category_name', 'purchase_year_month_str']).agg(
        total_orders=('order_item_id', 'count'),
        late_rate=('is_late_delivery', 'mean')
    ).reset_index()

    category_trend_df['late_rate'] = category_trend_df['late_rate'] * 100

    # Export this tiny summary table INSTEAD of main_df
    category_trend_df.to_parquet(export_dir + 'category_trend.parquet', index=False)
    # ==========================================

    # Export the rest of the lightweight dataframes
    importance_gain_df.to_parquet(export_dir + 'importance_gain.parquet', index=False)
    master_forecast_df.to_parquet(export_dir + 'master_forecast.parquet', index=False)
    geo_demand.to_parquet(export_dir + 'geo_demand.parquet', index=False)
    warehouses_df.to_csv(export_dir + 'warehouses.csv', index=False)
    sizing_df.to_parquet(export_dir + 'sizing_base.parquet', index=False)

    # Export LightGBM Model
    joblib.dump(lgb_model_clean, export_dir + 'lgb_delay_model.joblib')

    # Export Prophet Models
    prophet_dir = export_dir + 'prophet_models/'
    if not os.path.exists(prophet_dir):
        os.makedirs(prophet_dir)

    for state, model in trained_models.items():
        with open(prophet_dir + f'prophet_model_{state}.json', 'w') as fout:
            json.dump(model_to_json(model), fout)

    print(">>> Export Complete. Total frontend data payload should now be under 5MB.")



def aggregate_stats_per_category(main_df):
    category_stats = main_df.groupby('product_category_name').agg(
        average_freight_value=('freight_value', 'mean'),
        average_payment_value=('payment_value', 'mean'),
        average_payment_installments=('payment_installments', 'mean'),
        average_product_volume_cm3=('product_volume_cm3', 'mean'),
        average_product_weight_g=('product_weight_g', 'mean'),
        average_product_length_cm=('product_length_cm', 'mean'),
        average_product_height_cm=('product_height_cm', 'mean'),
        average_product_width_cm=('product_width_cm', 'mean'),
    ).reset_index()
    return category_stats


if __name__ == "__main__":
    folder = 'data/'
    print(">>> 1. Loading and cleaning data...")
    main_df = load_data(folder)
    main_df = preprocess_data(main_df)
    category_stats = aggregate_stats_per_category(main_df)
    category_stats.to_parquet('category_stats.parquet', index=False)
    print("\n>>> 2. Running EDA visualizations...")
    EDA(main_df)
    print("\n>>> 3. Preparing data for Machine Learning...")
    X_train_rf, X_test_rf, X_train_lgb, X_test_lgb, y_train, y_test, categorical_cols, X, y = forest_models_data_prep(
        main_df)

    train_random_forest(X_train_rf, y_train, X_test_rf, y_test)
    train_lightgbm(X, X_train_lgb, y_train, X_test_lgb, y_test, categorical_cols)

    print("\n>>> 4. Running Time-Series Forecasting...")
    ts_df = prepare_time_series_data(main_df)
    master_forecast_df, trained_models = train_prophet_models(ts_df)

    print("\n>>> 5. Running Geospatial Clustering...")
    expansion_df,geo_demand, X_coords, weights = prepare_geographic_data(main_df)

    plot_elbow_curve(X_coords, weights)

    expansion_df, hub_centers = train_weighted_kmeans(expansion_df, geo_demand, X_coords, weights, n_clusters=3)
    warehouses_df = KNN_address_lookup(expansion_df, hub_centers)

    warehouses_summary_plots(expansion_df,geo_demand,hub_centers,warehouses_df)

    print("\n>>> 6. Calculating Final Capacity Requirements...")
    hub_requirements, sizing_df = calculate_inventory_requirements(main_df, geo_demand, warehouses_df)

    print("\n==========================================")
    print("         PIPELINE RUN COMPLETE")
    print("==========================================")

    # Catch the LightGBM outputs
    lgb_model_clean, importance_gain_df = train_lightgbm(X, X_train_lgb, y_train, X_test_lgb, y_test, categorical_cols)

    # Run the Export
    export_dashboard_artifacts(
        main_df=main_df,
        importance_gain_df=importance_gain_df,
        lgb_model_clean=lgb_model_clean,
        master_forecast_df=master_forecast_df,
        trained_models=trained_models,
        geo_demand=geo_demand,
        warehouses_df=warehouses_df,
        sizing_df=sizing_df
    )