import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import time as t
import sklearn.preprocessing as pp
import sklearn.tree as tr
import sklearn.ensemble as es
import sklearn.metrics as m
import sklearn.linear_model as lm
import sklearn.neural_network as nn
import numpy as np
import warnings as w
w.filterwarnings('ignore')

# ===============================
# LOAD DATASET
# ===============================
data = pd.read_csv(r"C:\Users\Syed Ayaan Maheer\OneDrive\Desktop\abc\ai_12.csv")


# ===============================
# CORRELATION HEATMAP
# ===============================
plt.figure(figsize=(12,8))
sb.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Indian Student Performance Correlation Heatmap")
plt.show()

# ===============================
# GRAPH MENU
# ===============================
ch = 0
while(ch != 6):
    print("\n1.Class Distribution")
    print("2.Class by Gender")
    print("3.Class by State")
    print("4.Class by Grade")
    print("5.Class by Absence Days")
    print("6.Exit\n")

    ch = int(input("Enter Choice: "))

    if ch == 1:
        sb.countplot(x='Class', data=data, order=['L','M','H'])
        plt.title("Class Distribution")
        plt.show()

    elif ch == 2:
        sb.countplot(x='Gender', hue='Class', data=data)
        plt.title("Class by Gender")
        plt.show()

    elif ch == 3:
        sb.countplot(x='PlaceofBirth', hue='Class', data=data)
        plt.xticks(rotation=45)
        plt.title("Class by Indian State")
        plt.show()

    elif ch == 4:
        sb.countplot(x='GradeID', hue='Class', data=data)
        plt.title("Class by Grade")
        plt.show()

    elif ch == 5:
        sb.countplot(x='StudentAbsenceDays', hue='Class', data=data)
        plt.title("Class by Absence Days")
        plt.show()

print("Exiting Graph Section...\n")

# ===============================
# DATA PREPROCESSING
# ===============================

# Drop unnecessary columns
data = data.drop(['PlaceofBirth','SectionID','Topic','Semester',
                  'Relation','ParentAnsweringSurvey',
                  'ParentschoolSatisfaction'], axis=1)

# Encode categorical columns
for column in data.columns:
    if data[column].dtype == 'object':
        le = pp.LabelEncoder()
        data[column] = le.fit_transform(data[column].astype(str))

# Verify all columns are numeric
print("\nData types after encoding:")
print(data.dtypes)
print("\nData shape:", data.shape)

# Shuffle data
data = data.sample(frac=1).reset_index(drop=True)

# ===============================
# TRAIN TEST SPLIT
# ===============================
X = data.drop("Class", axis=1)
y = data["Class"]

# Convert all columns in X to numeric
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')

# Drop rows with NaN values
X = X.dropna()
y = y[X.index]

# Ensure proper data types
X = X.astype(float)
y = y.astype(int)

# Use the length of X (after dropping NaN) for the split, not the original data
split = int(len(X)*0.70)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# ===============================
# MODELS
# ===============================

models = {
    "Decision Tree": tr.DecisionTreeClassifier(),
    "Random Forest": es.RandomForestClassifier(),
    "Perceptron": lm.Perceptron(),
    "Logistic Regression": lm.LogisticRegression(max_iter=1000),
    "Neural Network": nn.MLPClassifier(max_iter=1000)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = m.accuracy_score(y_test, predictions)

    print("\n============================")
    print("Model:", name)
    print("Accuracy:", round(accuracy,3))
    print(m.classification_report(y_test, predictions))

# ===============================
# USER INPUT PREDICTION
# ===============================

choice = input("\nDo you want to test specific input (y/n): ")

if choice.lower() == 'y':

    raised = int(input("Enter Raised Hands (0-100): "))
    resources = int(input("Enter Visited Resources (0-100): "))
    discussion = int(input("Enter Discussions (0-100): "))
    absence = input("Enter Absence (Under-7 / Above-7): ")

    if absence == "Under-7":
        absence = 1
    else:
        absence = 0

    test_array = np.array([raised, resources, discussion, absence]).reshape(1,-1)

    print("\nPredictions:")

    for name, model in models.items():
        pred = model.predict(test_array)
        print(name, ":", pred[0])

else:
    print("Exiting Program...")
