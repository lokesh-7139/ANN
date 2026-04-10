import pandas as pd

def load_and_clean_data(file_path):
    df = pd.read_excel(file_path)
    df = df.dropna()

    df.columns = [
        "AC_distance", "R_b", "R_1", "R_drift",
        "R_cavity", "L_cavity", "L_drift", "d",
        "Power", "Frequency"
    ]

    for col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("(+)", "", regex=False)
            .str.replace(" ", "")
        )
        
    df = df.astype(float)
    return df


def split_features_targets(df):
    X = df[[
        "AC_distance", "R_b", "R_1", "R_drift",
        "R_cavity", "L_cavity", "L_drift", "d"
    ]].values

    y = df[["Power", "Frequency"]].values

    return X, y