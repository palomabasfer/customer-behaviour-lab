import pandas as pd

def profile_segments(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    return df.groupby(label_col).mean()
