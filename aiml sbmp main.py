
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import accuracy_score, mean_squared_error, confusion_matrix


data = pd.read_csv("battery_dataset.csv")

print("First 5 rows:\n", data.head())


data = data.dropna()


if "Battery_ID" in data.columns:
    data = data.drop("Battery_ID", axis=1)

print("\nData Types:\n", data.dtypes)


data.hist(figsize=(10,8))
plt.suptitle("Histogram of Features")
plt.show()


sns.pairplot(data)
plt.show()


numeric_data = data.select_dtypes(include=[np.number])

plt.figure(figsize=(8,6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


if "Health_Status" in data.columns:

    X = data.drop("Health_Status", axis=1)
    y = data["Health_Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    
    dt = DecisionTreeClassifier()
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)

    print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))

   
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

   
    importance = rf.feature_importances_

    plt.figure(figsize=(10,5))
    plt.bar(X.columns, importance)
    plt.xticks(rotation=45)
    plt.title("Feature Importance")
    plt.show()


if "Battery_Capacity" in data.columns:

    X_reg = data.drop("Battery_Capacity", axis=1)
    y_reg = data["Battery_Capacity"]

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    lr = LinearRegression()
    lr.fit(X_train_r, y_train_r)

    y_pred_r = lr.predict(X_test_r)

    print("\nRegression MSE:", mean_squared_error(y_test_r, y_pred_r))


kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(numeric_data)

data["Cluster"] = clusters


plt.scatter(numeric_data.iloc[:,0], numeric_data.iloc[:,1], c=clusters)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("K-Means Clustering")
plt.show()


from collections import deque

graph = {
    'A': ['B', 'C'],
    'B': ['D'],
    'C': ['E'],
    'D': [],
    'E': []
}

def bfs(start):
    visited = []
    queue = deque([start])

    while queue:
        node = queue.popleft()
        if node not in visited:
            visited.append(node)
            queue.extend(graph[node])

    return visited

print("\nBFS Traversal:", bfs('A'))
