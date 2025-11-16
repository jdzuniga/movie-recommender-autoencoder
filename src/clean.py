import pandas as pd
import numpy as np
from collections import Counter
from config import ROOT, DATA_DIR


movie_id_converter = {"tconst": lambda id: np.uint32(id.replace("tt", ""))}


def load_ratings():
    ratings_dtypes = {"averageRating": np.float32,
                    "numVotes": np.uint32}

    ratings = pd.read_csv(ROOT / DATA_DIR / "title.ratings.tsv",
                        dtype=ratings_dtypes,
                        converters=movie_id_converter,
                        delimiter="\t")
    return ratings

def load_basics():
    basics_dtypes = {"titleType": "category",
                 "isAdult": np.uint16}
    basics_cols = ["tconst", "titleType", "primaryTitle", "isAdult", "startYear", "runtimeMinutes", "genres"]

    basics = pd.read_csv(ROOT / DATA_DIR / "title.basics.tsv",
                            delimiter="\t",
                            na_values="\\N",
                            dtype=basics_dtypes,
                            converters=movie_id_converter,
                            usecols=basics_cols)
    return basics


def load_crew():
    crew = pd.read_csv(ROOT / DATA_DIR /  "title.crew.tsv",
                    converters=movie_id_converter, 
                    delimiter="\t",
                    na_values="\\N")
    return crew


def clean_basics(basics):
    # Remove adult content
    not_adult = basics["isAdult"] == 0
    basics = basics[not_adult]
    basics.drop("isAdult", axis=1, inplace=True)

    # Remove non relevent categories
    basics = basics[~(basics["titleType"].isin(["videoGame", "tvEpisode", "tvPilot", "tvShort", "tvSpecial"]))]

    # Remove samples with missing titles
    basics.dropna(subset=["primaryTitle"], inplace=True)

    # type
    basics["startYear"] = basics["startYear"].astype("Int16")
    basics["runtimeMinutes"] = basics["runtimeMinutes"].astype("Float32")

    # Imputate missing genre
    basics["genres"] = basics["genres"].fillna("Unknown")

    return basics


def clean_crew(crew):
    # Imputate missing values
    crew = crew.fillna("Unknown")
    return crew


def keep_most_voted(data, percentile=0.95):
    threshold = data["numVotes"].quantile(percentile)
    data = data[data["numVotes"] >= threshold]
    
    def add_weighted_rating():
        min_votes = threshold

        avg_rating = data["averageRating"].mean()

        data["weightedRating"] = ((data["numVotes"] / (data["numVotes"] + min_votes)) * data["averageRating"] + (min_votes / (data["numVotes"] + min_votes)) * avg_rating).astype(np.float32)

        return data

    return add_weighted_rating()


def clean_data(data):
    data.rename(columns={"tconst": "movieId", "titleType": "type"}, inplace=True)

    data.reset_index(drop=True, inplace=True)

    # Imputate by using type median
    data["runtimeMinutes"] = (
    data["runtimeMinutes"]
    .astype(float)
    .fillna(data.groupby("type")["runtimeMinutes"].transform("median"))
    .fillna(data["runtimeMinutes"].median())
    .round()
    .astype("int32")
    )

    # format
    data["genres"] = data["genres"].apply(lambda x: x.split(","))
    data["directors"] = data["directors"].apply(lambda x: x.split(","))
    data["writers"] = data["writers"].apply(lambda x: x.split(","))
    
    return data


def keep_popular_multicategorical(data, directors_max=500, writers_max=1000):
    all_directors = [d for sublist in data['directors'] for d in sublist]
    top_directors = {d for d, _ in Counter(all_directors).most_common(directors_max)}
    data["directors"] = data["directors"].apply(lambda lst: [d if d in top_directors else "Other" for d in lst])

    all_writers = [d for sublist in data['writers'] for d in sublist]
    top_writers = {d for d, _ in Counter(all_writers).most_common(writers_max)}
    data["writers"] = data["writers"].apply(lambda lst: [d if d in top_writers else "Other" for d in lst])

    return data



def main():
    print("Cleaning data...")
    ratings = load_ratings()
    basics = load_basics()
    crew = load_crew()

    basics = clean_basics(basics)
    crew = clean_crew(crew)

    data = pd.merge(basics, ratings, on="tconst", how="inner")
    data = pd.merge(data, crew, on="tconst", how="inner")

    data = keep_most_voted(data)

    data = clean_data(data)

    data = keep_popular_multicategorical(data, directors_max=200, writers_max=400)

    data.to_csv(ROOT / DATA_DIR / "data.csv", index=False)
    print("Done")


if __name__ == "__main__":
    main()
