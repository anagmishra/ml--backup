from sklearn.tree import export_graphviz
import graphviz
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("adult_with_column_headings.csv")

print(data.head())
print(data.info())

x = data[["age","workclass","fnlwgt","education","education_num","marital_status","occupation","relationship","race","sex","capital_gain","capital_loss","hours_per_week","native_country"]]
y = data["income"]

le = preprocessing.LabelEncoder()
oe = preprocessing.OrdinalEncoder()

x = oe.fit_transform(x)
y = le.fit_transform(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)
print(y_train.shape)

model = RandomForestClassifier(n_estimators=100)
model.fit(x_train, y_train)

y_predictions = model.predict(x_test)

matrix = confusion_matrix(y_test, y_predictions)

sns.heatmap(matrix, annot = True, fmt = 'd')

plt.title("Confusion Matrix")
plt.show()

print("Classification Report:")
print(classification_report(y_test, y_predictions))

model2 = DecisionTreeClassifier(criterion="entropy", random_state=1)
model2.fit(x_train, y_train)

y_predictions = model2.predict(x_test)

matrix = confusion_matrix(y_test, y_predictions)

sns.heatmap(matrix, annot = True, fmt = 'd')

plt.title("Confusion Matrix")
plt.show()

print("Classification Report:")
print(classification_report(y_test, y_predictions))

x = data[["age","workclass","fnlwgt","education","education_num","marital_status","occupation","relationship","race","sex","capital_gain","capital_loss","hours_per_week","native_country"]]

dot_data = export_graphviz(
    model2,
    out_file=None,
    feature_names=x.columns,
    class_names=le.inverse_transform(np.unique(y)).tolist(),
    filled=True,
    rounded=True,
    special_characters=True
)

graph = graphviz.Source(dot_data)
graph.render("adult_decision_tree")
graph.view()