import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,accuracy_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from data_loader import load_dataset
from feature_engineering import extract_features
from preprocessing import preprocess_features

print("Loading dataset...")

signals, labels = load_dataset("data")

if len(signals) == 0:
    raise Exception(
        "No dataset files found. Check if dataset is extracted inside the 'data' folder."
    )

print("Samples loaded:", len(signals))

print("Extracting features...")

features = []

for signal in signals:
    features.append(extract_features(signal))

X = np.array(features)
y = np.array(labels)

print("Feature shape:", X.shape)

print("Preprocessing...")

X = preprocess_features(X)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

models = {

    "RandomForest":RandomForestClassifier(n_estimators=300,max_depth=12),

    "SVM":SVC(probability=True),

    "KNN":KNeighborsClassifier(n_neighbors=5)
}

best_model = None
best_acc = 0

for name,model in models.items():

    print("\nTraining",name)

    model.fit(X_train,y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test,pred)

    print("Accuracy:",acc)
    print(classification_report(y_test,pred))

    if acc > best_acc:
        best_acc = acc
        best_model = model

print("\nBest Model Accuracy:",best_acc)

joblib.dump(best_model,"models/model.pkl")

print("Model saved in models/model.pkl")