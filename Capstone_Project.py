import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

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
    print(matches)

RecommendGames("Minecraft", data, sm_matrix)