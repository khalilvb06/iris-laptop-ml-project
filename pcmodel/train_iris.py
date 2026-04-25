import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# 1. Load the Data
print("Loading Iris dataset...")
dataset = pd.read_csv("iris.csv")

# Separate features (X) and target variable (y)
X = dataset.drop('species', axis=1)
y = dataset['species']

print(f"Features: {X.columns.tolist()}")
print(f"Target classes: {y.unique().tolist()}")

# 2. Create Preprocessing and Pipeline
# We use StandardScaler because features like sepal length and petal length are numeric
preprocessor = StandardScaler()

# Create a pipeline combining preprocessing and the model
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 3. Train-Test Split
# Using stratify=y to ensure equal class distribution in train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# 4. Cross Validation on the Training set
print("\nEvaluating model using Cross-Validation...")
# Using StratifiedKFold for classification tasks
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')

print(f"Cross-Validation Accuracy scores: {cv_scores}")
print(f"Average CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 5. Train the Final Model & Evaluate
print("\nTraining the final model on the full training set...")
pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred = pipeline.predict(X_test)

# 6. Evaluation Metrics
print("\n--- Final Model Evaluation on Test Set ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
