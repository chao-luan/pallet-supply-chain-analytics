import pandas as pd

def build_next_week_frame(df_feat: pd.DataFrame) -> pd.DataFrame:
    latest_week = df_feat.groupby(["customer_name","product_name"])['week_start_date'].max().reset_index()
    latest_rows = pd.merge(df_feat, latest_week, on=["customer_name","product_name","week_start_date"], how="inner")
    latest_rows["week_start_date"] = latest_rows["week_start_date"] + pd.Timedelta(days=7)
    return latest_rows
