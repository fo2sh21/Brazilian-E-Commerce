import pandas as pd

df = pd.read_parquet('dash_assets/main_df.parquet')
print(df.head())