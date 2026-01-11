import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt
import seaborn as sns


data = pd.read_csv('UnemploymentinIndia.csv')
data.head()

data.info()
data.describe()

data.isnull().sum()
data = data.dropna()
data.isnull().sum()
data.duplicated().sum()
data = data.drop_duplicates()
data.duplicated().sum()

#Overall Unemployment Tre
plt.figure(figsize=(10,6))
sns.lineplot(data=data, x=' Date', y=' Estimated Unemployment Rate (%)', marker='o')
plt.title('Overall Unemployment Rate in India Over Years')
plt.xlabel('Year')
plt.ylabel('Unemployment Rate (%)')
plt.grid()
plt.show()



plt.figure(figsize=(15,10))
sns.lineplot(data= data, x=' Estimated Unemployment Rate (%)',y ='Region', marker='o')
plt.title('Unemployment Rate by Region')
plt.xlabel('Unemployment Rate (%)')

plt.ylabel('Region')
plt.grid()
plt.show()

#Impact of COVID-19
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Check column names (IMPORTANT)
print(data.columns)

# Rename Date column to remove extra space
data.rename(columns={' Date': 'Date'}, inplace=True)

# Convert Date column to datetime
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')

# Remove invalid dates
data = data.dropna(subset=['Date'])

# Filter COVID period (CORRECT WAY)
covid_data = data[
    (data['Date'] >= '2019-12-30') &
    (data['Date'] <= '2021-12-30')
]

# Plot
plt.figure(figsize=(10,6))
sns.lineplot(
    data=covid_data,
    x='Date',
    y=' Estimated Unemployment Rate (%)',
    hue='Region',
    marker='o'
)

plt.title('Impact of COVID-19 on Unemployment Rate in India')
plt.xlabel('Year')
plt.ylabel('Unemployment Rate (%)')
plt.grid(True)
plt.show()


#Seasonal Trend Analysis

data['Month'] = data['Date'].dt.month
monthly_trend = data.groupby('Month')[' Estimated Unemployment Rate (%)'].mean().reset_index()
plt.figure(figsize=(10,6))
sns.lineplot(data=monthly_trend, x='Month', y=' Estimated Unemployment Rate (%)', marker='o')
plt.title('Seasonal Trend of Unemployment Rate in India')
plt.xlabel('Month')
plt.ylabel('Average Unemployment Rate (%)')
plt.grid()
plt.show()