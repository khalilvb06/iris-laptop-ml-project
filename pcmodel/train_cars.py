import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

# 1. Load the Data
print("Loading Cars dataset...")
dataset = pd.read_csv("cars.csv")

# Drop 'id' column as it is not a feature
if 'id' in dataset.columns:
    dataset = dataset.drop('id', axis=1)

# Ensure target column is numeric
if dataset['prix_euro'].dtype == object or str(dataset['prix_euro'].dtype) == 'string':
    dataset['prix_euro'] = dataset['prix_euro'].astype(str).str.replace(',', '').astype(float)

# --- IMPROVEMENT 1: Remove price outliers using IQR ---
Q1 = dataset['prix_euro'].quantile(0.05)
Q3 = dataset['prix_euro'].quantile(0.95)
IQR = Q3 - Q1
dataset = dataset[(dataset['prix_euro'] >= Q1 - 1.5 * IQR) & (dataset['prix_euro'] <= Q3 + 1.5 * IQR)]
print(f"Dataset size after outlier removal: {len(dataset)} rows")

# Separate features (X) and target variable (y)
X = dataset.drop('prix_euro', axis=1)
y = dataset['prix_euro']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
numeric_cols = X.select_dtypes(exclude=['object', 'string']).columns.tolist()

# 2. Create Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ('num', StandardScaler(), numeric_cols)
    ]
)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# --- IMPROVEMENT 2: Better hyperparameters + add GradientBoosting ---
models = [
    ('Linear Regression', LinearRegression()),
    ('KNN', KNeighborsRegressor(n_neighbors=7, weights='distance')),  # distance weighting helps
    ('Decision Tree', DecisionTreeRegressor(random_state=42, max_depth=10, min_samples_split=5)),
    ('Random Forest', RandomForestRegressor(n_estimators=200, random_state=42, max_features='sqrt', min_samples_leaf=2)),
    ('Gradient Boosting', GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)),
    ('SVR', TransformedTargetRegressor(regressor=SVR(kernel='rbf', C=10, gamma='scale'), transformer=StandardScaler()))
]

print("\n" + "="*50)
print("Evaluating All Models (Cross Validation & Test Set)")
print("="*50)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

best_name = ""
best_r2 = -1

for name, model in models:
    print(f"\n--- Testing Algorithm: {name} ---")

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    # Cross Validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=kf, scoring='neg_mean_squared_error')
    cv_rmse = np.sqrt(-cv_scores)

    # R2 for CV
    cv_r2_scores = cross_val_score(pipeline, X_train, y_train, cv=kf, scoring='r2')
    cv_r2 = max(0, cv_r2_scores.mean() * 100)

    print(f"Cross-Validation Results:")
    print(f"   - Average CV RMSE: {cv_rmse.mean():.2f} EUR (+/- {cv_rmse.std():.2f} EUR)")
    print(f"   - Average CV R2:   {cv_r2:.2f}%")

    # Train on full training set and evaluate on test set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = max(0, r2_score(y_test, y_pred) * 100)

    print(f"Test Set Evaluation:")
    print(f"   - Test RMSE: {test_rmse:.2f} EUR")
    print(f"   - Test MAE:  {test_mae:.2f} EUR")
    print(f"   - Test R2:   {test_r2:.2f}%")
    print("-" * 40)

    if test_r2 > best_r2:
        best_r2 = test_r2
        best_name = name

print(f"\n{'='*50}")
print(f"Best Model: {best_name} with Test R2 = {best_r2:.2f}%")
print(f"{'='*50}")
