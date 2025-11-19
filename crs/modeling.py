import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Data/iris.csv')  # Assuming the dataset is in a CSV file named 'iris.csv'



X = df.drop('Species', axis=1)
y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)    

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_model.score(X_test_scaled, y_test)
print("Random Forest Model Accuracy:", rf_model.score(X_test_scaled, y_test))



# Define the ANN model

le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)

ANN_model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(3, activation='softmax')
])
ANN_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
ANN_model.fit(X_train_scaled, y_train_encoded, epochs=50)

y_pred = ANN_model.predict(X_test_scaled)
y_pred_classes = tf.argmax(y_pred, axis=1).numpy()
print(classification_report(y_test, le.inverse_transform(y_pred_classes)))