import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

root_dir = "data"
df = pd.read_csv(os.path.join(root_dir,"Titanic-Dataset.csv"))
df.dropna(inplace=True)

x = df.drop(["Survived"], axis=1)
y = df["Survived"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

train_data = x_train.join(y_train)

# train_data.hist(figsize=(15, 8))
# plt.suptitle("Train Dataset")
# plt.show()

df["Fare"] = np.log(df["Fare"] + 1)

train_data["family_size"] = train_data["SibSp"] + train_data["Parch"] + 1
train_data["fare_per_person"] = train_data["Fare"] / train_data["family_size"]

# sns.heatmap(train_data.corr(numeric_only=True), annot=True, cmap="YlGnBu")
# plt.show()

x_train = train_data.drop(["Survived"], axis=1)
y_train = train_data["Survived"]

x_train = x_train.select_dtypes(include=np.number)

forest_classifier = RandomForestClassifier()
forest_classifier.fit(x_train, y_train)

test_data = x_test.join(y_test)

df["Fare"] = np.log(df["Fare"] + 1)

test_data["family_size"] = test_data["SibSp"] + test_data["Parch"] + 1
test_data["fare_per_person"] = test_data["Fare"] / test_data["family_size"]

x_test = test_data.drop(["Survived"], axis=1)
y_test = test_data["Survived"]

x_test = x_test.select_dtypes(include=np.number)

forest_classifier = RandomForestClassifier()
forest_classifier.fit(x_train, y_train)

score = forest_classifier.score(x_test, y_test)   
print("Score: ", score)

joblib.dump(forest_classifier, "model.joblib")

predictions = forest_classifier.predict(x_test)
probabilities = forest_classifier.predict_proba(x_test)

results = x_test.copy()
results["Actual"] = y_test.values
results["Predicted"] = predictions
results["Survived_Prob"] = probabilities[:, 1]

print(results.head(20))