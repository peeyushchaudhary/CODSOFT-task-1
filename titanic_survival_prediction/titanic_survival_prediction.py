# Titanic Survival Prediction

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print(">>> Script started")

# 1. Load dataset (use your uploaded file name)
data = pd.read_csv("Titanic-Dataset.csv")
print(">>> Dataset loaded successfully!")
print("Shape of dataset:", data.shape)
print(data.head(), "\n")

# 2. Drop irrelevant columns (only if they exist)
data = data.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1, errors="ignore")
print(">>> Irrelevant columns dropped")

# 3. Handle missing values
if "Age" in data.columns:
    data["Age"].fillna(data["Age"].median(), inplace=True)
if "Embarked" in data.columns:
    data["Embarked"].fillna(data["Embarked"].mode()[0], inplace=True)
if "Fare" in data.columns:
    data["Fare"].fillna(data["Fare"].median(), inplace=True)
print(">>> Missing values handled")

# 4. Encode categorical variables
label_enc = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = label_enc.fit_transform(data[col].astype(str))
print(">>> Categorical variables encoded")

# 5. Define features and target
if "Survived" not in data.columns:
    raise ValueError("Dataset must contain a 'Survived' column as target variable")

X = data.drop("Survived", axis=1)
y = data["Survived"]
print(">>> Features and target prepared")

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(">>> Dataset split into training and testing sets")

# 7. Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print(">>> Model trained")

# 8. Make predictions
y_pred = model.predict(X_test)

# 9. Evaluate model
print("\n>>> Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

print(">>> Script finished")
