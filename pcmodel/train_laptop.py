import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# 1. Load the Data
print("Loading dataset...")
dataset = pd.read_csv("LaptopPriceDZ.csv")

# 2. Clean the target column 'price_dzd'
print("Cleaning data...")
# Force conversion to string, remove commas, and convert to float
dataset['price_dzd'] = dataset['price_dzd'].astype(str).str.replace(',', '').astype(float)

# Separate features (X) and target variable (y)
X = dataset.drop('price_dzd', axis=1)
y = dataset['price_dzd']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
numeric_cols = X.select_dtypes(exclude=['object', 'string']).columns.tolist()

print(f"Categorical columns: {categorical_cols}")
print(f"Numerical columns: {numeric_cols}")

# 3. Create Preprocessing and Pipeline
# Create a ColumnTransformer with OneHotEncoder for categorical columns
# handle_unknown='ignore' ensures that unseen categories in the test set do not break the code
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ('num', 'passthrough', numeric_cols)
    ]
)

# Create a pipeline combining preprocessing and the model
# We use RandomForestRegressor as it usually performs very well on this kind of tabular data
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Cross Validation on the Training set
print("\nEvaluating model using Cross-Validation...")
# Using KFold to evaluate the entire pipeline to prevent data leakage during preprocessing
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=kf, scoring='neg_mean_squared_error')
cv_rmse = np.sqrt(-cv_scores)

print(f"Cross-Validation RMSE scores: {cv_rmse}")
print(f"Average CV RMSE: {cv_rmse.mean():.2f} (+/- {cv_rmse.std():.2f})")

# 5. Train the Final Model & Evaluate
print("\nTraining the final model on the full training set...")
pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred = pipeline.predict(X_test)

# 6. Evaluation Metrics
print("\n--- Final Model Evaluation on Test Set ---")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.2f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
