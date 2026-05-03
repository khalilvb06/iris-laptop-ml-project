import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# 1. Load the Data
print("Loading Legal dataset...")
dataset = pd.read_csv("dataset.csv")

# Ensure target column is numeric
dataset['crime_category'] = dataset['crime_category'].astype(int)

# Separate features (X) and target variable (y)
# Drop 'crime_name' as it is just an informative string label
X = dataset.drop(['crime_category', 'crime_name'], axis=1)
y = dataset['crime_category']

# Identify numerical columns (all features in this dataset are numeric codes)
numeric_cols = X.columns.tolist()

# 2. Create Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols)
    ]
)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Define all models
models = [
    ('Logistic Regression', LogisticRegression(max_iter=1000)),
    ('KNN', KNeighborsClassifier()),
    ('Decision Tree', DecisionTreeClassifier(random_state=42)),
    ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('SVC', SVC(gamma='auto'))
]

print("\n" + "="*50)
print("Evaluating All Models (Cross Validation & Test Set)")
print("="*50)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models:
    print(f"\n--- Testing Algorithm: {name} ---")
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    # Cross Validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=kf, scoring='accuracy')
    cv_acc = cv_scores.mean() * 100
    
    print(f"Cross-Validation Results:")
    print(f"   - Average CV Accuracy: {cv_acc:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
    
    # Train on full training set and evaluate on test set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    test_acc = accuracy_score(y_test, y_pred) * 100
    test_prec = precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100
    test_recall = recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100
    test_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100
    
    print(f"Test Set Evaluation:")
    print(f"   - Test Accuracy:  {test_acc:.2f}%")
    print(f"   - Test Precision: {test_prec:.2f}%")
    print(f"   - Test Recall:    {test_recall:.2f}%")
    print(f"   - Test F1 Score:  {test_f1:.2f}%")
    print("-" * 40)
