from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv(Path(__file__).with_name("train.csv"))


df = df.drop(columns=['Cabin'])
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])  


df = df.drop(columns=['Name', 'Ticket', 'PassengerId'])


df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})


X = df.drop(columns=['Survived'])  # input
y = df['Survived']                 # yang mau diprediksi


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print(f"Akurasi: {accuracy_score(y_test, y_pred) * 100:.2f}%")

from sklearn.metrics import confusion_matrix, classification_report


cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)


print("\nClassification Report:")
print(classification_report(y_test, y_pred))



data_baru = pd.DataFrame([[1, 1, 25, 0, 0, 100, 1]], 
    columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'])

hasil = model.predict(data_baru)
print(f"Prediksi: {'Selamat' if hasil[0] == 1 else 'Tidak Selamat'}")