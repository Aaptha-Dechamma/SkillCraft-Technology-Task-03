import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn import tree

# Load dataset
df = pd.read_csv("bank-full.csv", sep=';')

print("First 5 rows:")
print(df.head())

print("\nChecking null values:")
print(df.isnull().sum())

# Encode categorical features
df_encoded = pd.get_dummies(df, drop_first=True)

# Split into features and target
X = df_encoded.drop("y_yes", axis=1)
y = df_encoded["y_yes"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build Decision Tree
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Plot Tree
plt.figure(figsize=(25, 15))
tree.plot_tree(model, filled=True, feature_names=X.columns)
plt.show()
