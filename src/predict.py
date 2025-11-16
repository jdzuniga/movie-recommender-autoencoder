import numpy as np
import pandas as pd
from config import DATA_DIR, ROOT


def recommend(similarity_matrix, movie_idx, top_n=20):
    sims = similarity_matrix[movie_idx]
    top_indices = sims.argsort()[-top_n-1:-1][::-1]
    return top_indices, sims[top_indices]


def load_data():
    data = pd.read_csv(ROOT / DATA_DIR / "data.csv")
    return data


def main():
    data = load_data()
    similarity_matrix = np.load(ROOT / DATA_DIR / "similarity_matrix.npy")

    movie_id = 13577
    indices, distances = recommend(similarity_matrix, movie_id, top_n=20)

    result = pd.DataFrame(None, columns=[*data.columns, "similarity"])
    for idx, dist in zip(indices.flatten(), distances.flatten()):
        result.loc[len(result)] = data.loc[idx, :]
        result.loc[len(result)-1, "similarity"] = dist
    print(result["primaryTitle"])


if __name__ == "__main__":
    main()