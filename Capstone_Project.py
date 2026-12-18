import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

data = pd.read_csv("games.csv")
print(data.head())
print(data.info())

#data cleaning
data['Rating'] = data["Rating"].fillna(data["Rating"].mean())
data["Team"] = data["Team"].fillna(data["Team"].mode()[0])
data["Summary"] = data["Summary"].fillna(data["Summary"].mode()[0])
data = data.drop(columns = ["Unnamed: 0"])
data = data.drop(columns = ["Reviews"])
for char in ["[", "]", "'"]:
    data["Genres"] = data["Genres"].str.replace(char, "", regex=False)
    data["Team"] = data["Team"].str.replace(char, "", regex=False)
data["Genres"] = data["Genres"].str.strip()
data["Team"] = data["Team"].str.strip()
data["Release_Year"] = data["Release Date"].astype(str).str.extract(r"(\d{4})")
data["Release_Year"] = data["Release_Year"].fillna(data["Release_Year"].mode()[0])
data["Display_Rating"] = data["Rating"].round(1).astype(str) + "/5.0"
data = data.drop_duplicates(subset = "Title").reset_index(drop=True)
print(data.head())
print(data.info())

#Prepare the features
Genre_features = data["Genres"].str.get_dummies(sep = ", ")
min_rating = data["Rating"].min()
max_rating = data["Rating"].max()
norm_rating = (data["Rating"] - min_rating)/(max_rating-min_rating)
features_df = Genre_features.copy()
features_df["norm_rating"] = norm_rating
features_array = features_df.values
print(features_array)

sm_matrix = cosine_similarity(features_array, features_array)
def RecommendGames(title, data, sm_matrix, top_n = 10):
    title = title.lower()
    matches = data[data["Title"].str.lower()==title]
    if len(matches) == 0:
        print("Game title was not found in the dataset!")
    selected_index = matches.index[0]
    selected_row = data.loc[selected_index]
    selected_genres = set([g.strip() for g in selected_row["Genres"].split(",") if g.strip()])
    game_scores = sm_matrix[selected_index]
    scored_games = []
    for index, score in enumerate(game_scores):
        scored_games.append((index, score))
    scored_games.sort(key = lambda item: item[1], reverse = True)
    recommendations = []
    for index, score in scored_games:
        if index == selected_index:
            continue
        rec_row = data.loc[index]
        rec_genres = set([g.strip() for g in rec_row["Genres"].split(",") if g.strip()])
        shared_genres = list(selected_genres.intersection(rec_genres))
        if len(shared_genres) > 0:
            reason = f"Matches genre(s): {", ".join(shared_genres)}"
        else:
            reason = "Matches overall rating and playstyle profile"
        similarity_percent = round(score * 100, 1)
        recommendations.append({
            "title": rec_row["Title"],
            "genres": rec_row["Genres"],
            # "platform": rec_row["display_platform"],
            "release_year": rec_row["Release_Year"],
            "rating": rec_row["Display_Rating"],
            "similarity_score": similarity_percent,
            "explanation": reason,
        })
        if len(recommendations) == top_n:
            break
    return recommendations
# for r in RecommendGames("Fortnite", data, sm_matrix):
#     print(r)

def plot_recommendations(title, recs):
    if not recs:
        return
    names = [r["title"] for r in recs]
    scores = [r["similarity_score"] for r in recs]
    plt.figure(figsize = (10,7))
    plt.barh(range(len(names)), scores[::-1], color = "steelblue")
    plt.yticks(range(len(names)), names[::-1])
    plt.tight_layout()
    plt.show()
title = input("Enter the name of the game!")
recs = RecommendGames(title, data, sm_matrix)
plot_recommendations(title, recs)