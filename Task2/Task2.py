import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import seaborn as sns



data = pd.read_csv('Iris.csv')
data.head()
data.info()
data.describe()

data.isnull().sum()



#Create DataFrame
df = pd.DataFrame(data)
df = df.drop(columns=['Id'])
df['Species'] = df['Species'].astype('category').cat.codes
X = df.drop('Species', axis=1)
y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')
# Visualizations
plt.figure(figsize=(10, 6))
sns.pairplot(df, hue='Species')
plt.suptitle('Pairplot of Iris Dataset', y=1.02)
plt.show()
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
# Additional Visualizations
plt.figure(figsize=(10, 6))
sns.boxplot(data=df)
plt.title('Boxplot of Iris Features')
plt.show()
plt.figure(figsize=(10, 6))
sns.violinplot(data=df)
plt.title('Violin Plot of Iris Features')
plt.show()
plt.figure(figsize=(10, 6))
sns.histplot(data=df, kde=True)
plt.title('Histogram of Iris Features')
plt.show()
plt.figure(figsize=(10, 6))
sns.scatterplot(x='SepalLengthCm', y='SepalWidthCm', hue='Species', data=df)
plt.title('Sepal Length vs Width')
plt.show()
plt.figure(figsize=(10, 6))
sns.scatterplot(x='PetalLengthCm', y='PetalWidthCm', hue='Species', data=df)
plt.title('Petal Length vs Width')
plt.show()
plt.figure(figsize=(10, 6))
sns.countplot(x='Species', data=df) 
plt.title('Count of Each Species')
plt.show()
plt.figure(figsize=(10, 6))
sns.lineplot(data=df)
plt.title('Line Plot of Iris Features')
plt.show()


#Confusion Matrix of SepalLengthCm and SepalWidthCm



#bargraph of PetalLengthCm and PetalWidthCm
plt.figure(figsize=(10, 6))
sns.barplot(x='PetalLengthCm', y='PetalWidthCm', data=df)
plt.title('Barplot of Petal Length vs Petal Width')
plt.show()




