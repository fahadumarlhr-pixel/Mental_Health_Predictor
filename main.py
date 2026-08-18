import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV

df = pd.read_csv('Student Social Media And Mental Health Impact.csv')

# Data Cleaning :-
  # 1) To drop duplicates :-
df = df.drop_duplicates()

# 2) Converting negative or unrealitstic value to realistic value :-
df['Physical_Activity_Hours'] = df['Physical_Activity_Hours'].clip(lower=0)

# Skewness :-
num_cols = df.select_dtypes(include='number')
num_cols.skew()
# near to 0 -> Centralized (0.01, 0.002)
# negative -> Left Skewed (-1.56)
# poistive (greater than 0) -> Right Skewed (1.256)

# -----------------------------------------------------
# Feature Scaling :-
df['Country'].unique()

"""
Note : Since there are 111 unique contries, if we perform One-Hot Encoding
It will make 111 different columns that's why the country which comes very 
frequently will be mentioned in top 10 and other countries will rest 
in an new basket or column as Others. 
"""

top_countries = df['Country'].value_counts().index[:10].tolist()

def grouping_countries(country):
    if country in top_countries:
        return country 
    else:
        return 'Others'

df['Grouped_country'] = df['Country'].apply(grouping_countries)
df['Grouped_country'].value_counts()

# Train Test Split :-
# Handling Skewness, others, label-encoder and etc. 
"""
Applying Label Encoding to Stress_Level:
Since `Stress_Level` contains four ordered categories
Low, Medium, High, and Very High—we use Label Encoding
to convert them into numerical values, making the feature 
suitable for machine-learning models.
"""

skwewd_col = ['Study_Hours']

other_numeric_cols = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Sleep_Hours_Per_Night",
    "Physical_Activity_Hours"
]

ordinal_col = ['Stress_Level']   # Means Label Encoder

normal_col = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Grouped_country"
]

feature_col = skwewd_col + other_numeric_cols + ordinal_col + normal_col

X = df[feature_col]
y = df['Mental_Health_Score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# -----------------------------------------------------------

# Preprocessing using ColumnTransformer :-
# 1. Shewked Features :- (Shewkness handle and Scaled)
Shewked_pipelie = Pipeline(steps=[
    ('log_transform', FunctionTransformer(np.log1p)),
    ('scaler', StandardScaler())
])

# 2. Numeric Features :- (Scale)
Numeric_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# 3. Ordinal Feature :-  (Label Encoder)
Ordinal_Pipeline = Pipeline(steps=[
    ('Label_Encoder', OrdinalEncoder(
        categories=[['Low', 'Medium', 'High', 'Very High']]
    ))
])

# 4. Nominal Features (One Hot Encoding) :-
Normal_Pipeline = Pipeline(steps=[
    ('OneHotEncoder', OneHotEncoder(handle_unknown="ignore"))
])

# Preproccessor :- 
Preprocessor = ColumnTransformer(transformers=[
    ('Shewked', Shewked_pipelie, skwewd_col),
    ('Numeric', Numeric_pipeline, other_numeric_cols),
    ('Ordinal', Ordinal_Pipeline, ordinal_col),
    ('Normal', Normal_Pipeline, normal_col)
])

# Model Building :- 
lr_model = Pipeline(steps=[
    ('preprocessor', Preprocessor),
    ('regressor', LinearRegression())
])

lr_model.fit(X_train, y_train)

lr_preds = lr_model.predict(X_test)   # Testing Data
lr_preds_train = lr_model.predict(X_train)  # Training Data

lr_r2_testing = r2_score(y_test, lr_preds)         # Testing Data
lr_r2_training = r2_score(y_train, lr_preds_train)  # Training Data
lr_mae = mean_absolute_error(y_test, lr_preds)    # MAE score

print(f"Accuracy of Training {lr_r2_training}")
print(f"Accuracy of Testing {lr_r2_testing}")

# Random Forest Model :-
rf_model = Pipeline(steps=[
    ('preprocessor', Preprocessor),
    ('random forest', RandomForestRegressor(random_state=42))
])

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)          # Testing Data
rf_pred_train = rf_model.predict(X_train)   # Training Data

rf_r2_testing = r2_score(y_test, rf_pred)         # Testing Data
rf_r2_training = r2_score(y_train, rf_pred_train)  # Training Data
rf_mae = mean_absolute_error(y_test, rf_pred)    # MAE score

print(f"Accuracy of Testing {rf_r2_testing}")
print(f"Accuracy of Training {rf_r2_training}")

# Hyperparameter Tuning to the Random Forest :-
param_grid = {
    'random forest__n_estimators': [100, 200, 300],
    'random forest__max_depth': [5, 10, 15],
    'random forest__min_samples_split': [2, 5, 10],
    'random forest__min_samples_leaf': [1, 2, 4]
}

random_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_grid,
    n_iter=15,       # Run n No. of times
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1          # processor free
)

random_search.fit(X_train, y_train)

# Best Parameters needed for RF to behave outstanding :-
print("=" * 33)
print("Best Parameters for RF to behave outstanding :- ")
print(random_search.best_params_)
print('=' * 33)

rf_best_pipeline = random_search.best_estimator_
rf_best_preds = rf_best_pipeline.predict(X_test)

print(
    f"R2 Score for random forest after hyperparameter tuning "
    f"{r2_score(y_test, rf_best_preds)}"
)

print(
    f"MAE Score for random forest after hyperparameter tuning "
    f"{mean_absolute_error(y_test, rf_best_preds)}"
)

# Model Evaluation :-
print("\n" + "=" * 50)
print("              MODEL EVALUATION")
print("=" * 50)

# Linear Regression :-
print("\n----- Linear Regression -----")
print(f"R2 Score (Training) : {lr_r2_training:.4f}")
print(f"R2 Score (Testing)  : {lr_r2_testing:.4f}")
print(f"MAE Score           : {lr_mae:.4f}")

# Random Forest :-
rf_r2_testing = r2_score(y_test, rf_pred)
rf_r2_training = r2_score(y_train, rf_pred_train)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("\n----- Random Forest -----")
print(f"R2 Score (Training) : {rf_r2_training:.4f}")
print(f"R2 Score (Testing)  : {rf_r2_testing:.4f}")
print(f"MAE Score           : {rf_mae:.4f}")

# Random Forest After Hyperparameter Tuning :-
rf_tuned_r2 = r2_score(y_test, rf_best_preds)
rf_tuned_mae = mean_absolute_error(y_test, rf_best_preds)

print("\n----- Random Forest (Tuned) -----")
print(f"R2 Score            : {rf_tuned_r2:.4f}")
print(f"MAE Score           : {rf_tuned_mae:.4f}")

print("=" * 50)

# Save the Project :-
joblib.dump(rf_best_pipeline, "Mental_Health_Model.pkl")