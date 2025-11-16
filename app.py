from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from src.config import DATA_DIR, ROOT


app = Flask(__name__)

data = pd.read_csv(ROOT / DATA_DIR / "data.csv")
similarity_matrix = np.load(ROOT / DATA_DIR / "similarity_matrix.npy")

def recommend(similarity_matrix, movie_idx, top_n=10):
    sims = similarity_matrix[movie_idx]
    top_indices = sims.argsort()[-top_n-1:-1][::-1]
    return top_indices, sims[top_indices]

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        query = request.form["query"].lower()
        results = data[data["primaryTitle"].str.lower().str.contains(query, na=False)]
        results = results.reset_index().rename(columns={"index": "row_idx"})
        return render_template("results.html", results=results.to_dict(orient="records"))
    return render_template("index.html")

@app.route("/recommend/<int:movie_idx>")
def show_recommendations(movie_idx):
    top_indices, distances = recommend(similarity_matrix, movie_idx, top_n=20)
    recs = data.loc[top_indices].copy()
    recs["similarity"] = distances
    selected_movie = data.loc[movie_idx]
    return render_template(
        "recommendations.html",
        movie=selected_movie.to_dict(),
        recs=recs.to_dict(orient="records")
    )

if __name__ == "__main__":
    app.run(debug=True)