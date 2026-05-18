from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

print(iris.feature_names)
print(iris.target_names)

# Create dataframe
df = pd.DataFrame(X, columns=iris.feature_names)

df["species"] = y

print(df.head())

# Explore data
print(df.describe())

# Visualize data
sns.pairplot(df, hue="species")
plt.show()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

# Train model
model = RandomForestClassifier()

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print(y_pred)

# Evaluation
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

# Save confusion matrix
plt.savefig("outputs/confusion_matrix.png")

# Save trained model
joblib.dump(model, "outputs/iris_model.pkl")

plt.show()

print("Model and confusion matrix saved successfully.")