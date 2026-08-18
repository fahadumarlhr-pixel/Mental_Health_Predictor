# 🎓 Predicting Student Mental Health Score from Social Media Usage

"""
Problem: We're predicting a student's Mental_Health_Score (a continuous 
score from ~3 to ~10) using their social media habits, study time, sleep, 
physical activity, and stress level. This is a regression problem 
since the target is a number, not a category.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Loading Dataset :-
df = pd.read_csv('Student Social Media And Mental Health Impact.csv')

df.describe()

# Looking for number of rows and columns :-
df.shape

# Dealing with Null Values :-
df.isnull().sum()
df.duplicated().sum()
     
# EDA (Exploratory Data Analysis) :-
# 1) Creating hisplot on the output variable(Mental Health)
sns.histplot(df['Mental_Health_Score'], kde = True)
plt.grid()
plt.savefig("Mental_Health.png")
plt.close()


# 2) Correlation Map :-
sns.heatmap(df.corr(numeric_only = True), annot = True)
plt.grid()
plt.savefig("Correlation Map.png")
plt.close()


# 3) Stress vs Mental Health Graph :-
df['Stress_Level'].unique()

order = ['Low', 'Medium', 'High', 'Very High']
sns.boxplot(x='Stress_Level', y='Mental_Health_Score', data=df, order=order)

plt.grid()
plt.savefig("Stress vs Mental Health Graph.png")
plt.close()

# 4) Sleep Hours vs Mental Health Score :-
sns.scatterplot(x='Sleep_Hours_Per_Night', y='Mental_Health_Score', data=df)

plt.grid()
plt.savefig("Sleep Hours vs Mental Health Score.png")
plt.close()   

# 5) Most Usage App Count :-
df['Most_Used_Platform'].value_counts()
     
# 6) Most Usage Platform Graph Representation :-
plt.figure(figsize=(8,6))
sns.countplot(x=df['Most_Used_Platform'], order=df['Most_Used_Platform'].value_counts().index)
plt.xticks(rotation=90)

plt.grid()
plt.savefig("Most Usage Platform Graph Representation.png")
plt.close()   

# 7) Checking Outliers :-
num_col = df.select_dtypes(include = 'number') # int64 or float64 
Q1 = num_col.quantile(0.25)
Q3 = num_col.quantile(0.75)

IQR = Q3 - Q1 # Formula
 
Lower_bound = Q1 - 1.5 * IQR
Upper_bound = Q3 + 1.5 * IQR

outliers = (num_col < Lower_bound) | (num_col > Upper_bound)
print(outliers.sum())