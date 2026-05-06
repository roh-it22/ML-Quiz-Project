import pandas as pd

def missing_report(df):
    return pd.DataFrame({"Missing": df.isnull().sum()})