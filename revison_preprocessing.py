import pandas as pd
import numpy as np

data = pd.read_csv("data.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())
data['Salary'] = data["Salary"].fillna(data["Salary"].mean())
print(data["Salary"])
data["Age"] = data["Age"].fillna(data["Age"].mean())
print(data["Age"])
data["Country"] = data["Country"].fillna(data["Country"].mode()[0])
data["Country"] = data["Country"].str.strip()
data["Country"] = data["Country"].replace("Spain?", "Spain")
print(data["Country"].unique())
print(data["Country"])
