import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# CONFIGURATION
DATA_PATH = os.path.join('MP_Data_Hands', 'hand_keypoint_data.csv')
MODEL_PATH = os.path.join('hand_classifier.pkl')
# ---------------------

print("Starting Classifier Training...")

# 1. Load the Data
try:
    df = pd.read_csv(DATA_PATH)
    print(f"Data loaded successfully. Total rows: {len(df)}")
except FileNotFoundError:
    print(f"Error: Data file not found at {DATA_PATH}. Run data_collection.py first!")
    exit()

# 2. Separate Features (X) and Labels (y)
X = df.drop('class', axis=1) 
y = df['class']

# 3. Encode Labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"Detected Classes: {list(le.classes_)}")

# 4. Split Data for Training and Testing
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded)
print(f"Data Split: Train samples={len(X_train)}, Test samples={len(X_test)}")

# 5. Tuning
param_grid = {
    'n_estimators': [100, 200, 300], 
    'max_depth': [None, 10, 20],     
    'min_samples_split': [2, 5]      
}


grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42), 
    param_grid=param_grid, 
    cv=3,                
    scoring='accuracy', 
    n_jobs=-1,            
    verbose=1
)

print("Searching for best parameters and training Random Forest Classifier...")
grid_search.fit(X_train, y_train)

rf_classifier = grid_search.best_estimator_
print(f"Best parameters found: {grid_search.best_params_}")
print("Training Complete using Best Estimator.")


# 6. Evaluate the Model Performance
y_pred = rf_classifier.predict(X_test)

print("\n Model Evaluation ")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# Display a detailed report for each class
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# 7. Save the Trained Model and Label Encoder
with open(MODEL_PATH, 'wb') as f:
    pickle.dump({'model': rf_classifier, 'label_encoder': le}, f)

print(f"\nModel and Label Encoder successfully saved to {MODEL_PATH}")