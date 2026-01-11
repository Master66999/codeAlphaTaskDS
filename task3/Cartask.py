import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy  as np


data = pd.read_csv('cardata.csv')
data.head()
data.info()
data.isnull().sum()
data = data.dropna()



#Feature Engineering

data['Age'] = 2024 - data['Year']
data = data.drop('Year', axis=1)
data = data.drop('Car_Name', axis=1)
data = pd.get_dummies(data, drop_first=True)
data.corr()['Selling_Price'].sort_values()


#Split Features & Target
X = data.drop('Selling_Price', axis=1)
y = data['Selling_Price']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)    
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print('MAE:', mean_absolute_error(y_test, predictions)) 
print('MSE:', mean_squared_error(y_test, predictions))
print('R2 Score:', r2_score(y_test, predictions))   
import joblib
joblib.dump(model, 'car_price_model.pkl')
# Load the model (for future use)
# model = joblib.load('car_price_model.pkl')
# Example prediction


#comparison plot
comparison = pd.DataFrame({'Selling_Price': y_test, 'Present_Price': predictions})
comparison = comparison.reset_index(drop=True)
plt.figure(figsize=(10,6))
sns.lineplot(data=comparison)
plt.title('Actual vs Predicted Selling Prices')
plt.xlabel('Index')
plt.ylabel('Selling Price')
plt.show()





comparison1 = pd.DataFrame({'Car_Name': y_test, 'Owner': predictions})
comparison1 = comparison1.reset_index(drop=True)
plt.figure(figsize=(10,6))
sns.lineplot(data=comparison1)
plt.title('Actual vs Predicted Selling Prices')
plt.xlabel('Index')
plt.ylabel('Selling Price')
plt.show()

comparison2 = pd.DataFrame({'Car_Name': y_test, 'Year': predictions})
comparison2 = comparison2.reset_index(drop=True)
plt.figure(figsize=(10,6))
sns.lineplot(data=comparison1)
plt.title('Actual vs Predicted Selling Prices')
plt.xlabel('Index')
plt.ylabel('Selling Price')
plt.show()

#Make Predictions

sample_data = X_test.iloc[0:5]
sample_predictions = model.predict(sample_data)
print("Sample Predictions:", sample_predictions)
sample_data
print("Actual Prices:", y_test.iloc[0:5].values)
sample_data
print("Actual Prices:", y_test.iloc[0:5].values)
sample_data
print("Actual Prices:", y_test.iloc[0:5].values)
sample_data

print("Actual Prices:", y_test.iloc[0:5].values)

print("Actual Prices:", y_test.iloc[0:5].values)
sample_data