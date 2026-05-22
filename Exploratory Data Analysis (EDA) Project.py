import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
print("PROJECT STARTED")
iris = load_iris()
data = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)
data['target'] = iris.target
print("
FIRST 5 ROWS")
print(data.head())
print("
DATA INFORMATION")
print(data.info())
print("
STATISTICS")
print(data.describe())
print("
MISSING VALUES")
print(data.isnull().sum())
plt.figure(figsize=(6,4))
plt.hist(data['sepal length (cm)'])
plt.title('Sepal Length')
plt.xlabel('Value')
plt.ylabel('Count')
plt.show()
plt.figure(figsize=(6,4))
plt.scatter(
    data['sepal length (cm)'],
    data['petal length (cm)']
)
plt.title('Sepal vs Petal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')
plt.show()
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=data)
plt.title('Flower Types Count')
plt.show()
plt.figure(figsize=(8,5))
correlation = data.corr()
sns.heatmap(correlation, annot=True)
plt.title('Correlation Heatmap')
plt.show()
print("
TRAINING MODEL")
X = data.drop('target', axis=1)
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("
MODEL ACCURACY")
print(round(accuracy * 100, 2), "%")
sample = [[5.1, 3.5, 1.4, 0.2]]
result = model.predict(sample)
print("
SAMPLE PREDICTION")
print("Predicted Flower Type:", result[0])
print("
PROJECT COMPLETED SUCCESSFULLY")
