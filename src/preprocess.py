import numpy as np
import pandas as pd
import ast
from scipy.stats import boxcox
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from config import ROOT, DATA_DIR


def load_data():
    data = pd.read_csv(ROOT / DATA_DIR / "data.csv")
    return data


def fix_list_format(data):
    str_list_cols = ["genres", "directors", "writers"]
    for col in str_list_cols:
        data[col] = data[col].apply(ast.literal_eval)

    return data

def main():
    data = load_data()

    data = fix_list_format(data)

    # transform asymetric data
    startYear_trans, _ = boxcox(data["startYear"])
    runtimeMinutes_trans = np.array(np.log(data["runtimeMinutes"]))

    # scale
    robust_scaler = RobustScaler()
    startYear_scaled = robust_scaler.fit_transform(startYear_trans.reshape(-1, 1))

    X_temp = np.hstack([runtimeMinutes_trans.reshape(-1, 1), np.array(data["weightedRating"]).reshape(-1, 1)])

    standard_scaler = StandardScaler()
    scaled = standard_scaler.fit_transform(X_temp)

    # scaled and transformed data
    X_numeric = np.hstack([startYear_scaled, scaled])    

    mlb_genres = MultiLabelBinarizer()
    data_mlb_genres = mlb_genres.fit_transform(data["genres"])

    mlb_dir = MultiLabelBinarizer()
    data_mlb_dir = mlb_dir.fit_transform(data["directors"])

    mlb_wri = MultiLabelBinarizer()
    data_mlb_wri = mlb_wri.fit_transform(data["writers"])

    onehot = OneHotEncoder(sparse_output=False)
    data_onehot = onehot.fit_transform(data[["type"]]).astype(bool)

    tfidf = TfidfVectorizer(
        max_features=500,
        ngram_range=(1, 2),
        min_df = 2,
        max_df=0.8,
        stop_words="english",
        dtype=np.float32,
    )
    data_tfidf = tfidf.fit_transform(data["primaryTitle"])

    X = np.hstack([X_numeric, data_onehot, data_mlb_genres, data_mlb_dir, data_mlb_wri, data_tfidf.toarray()], dtype=np.float32)
    print(f"sample size: {X.shape[0]}, features: {X.shape[1]}")
    np.save(ROOT / DATA_DIR / "X.npy", X)


if __name__ == "__main__":
    main()