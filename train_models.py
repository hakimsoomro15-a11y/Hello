# train_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

os.makedirs("models", exist_ok=True)

# =========================
# 1. Exoplanet Prediction
# =========================
url = "https://raw.githubusercontent.com/owid/owid-datasets/master/datasets/Exoplanets/Exoplanets.csv"
exo_df = pd.read_csv(url)
exo_df = exo_df[['pl_name', 'pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_eqt']].dropna()
exo_df['habitable'] = np.where((exo_df['pl_rade']<2) & (exo_df['pl_eqt']<400), 1, 0)

X = exo_df[['pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_eqt']]
y = exo_df['habitable']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
exo_model = RandomForestClassifier(n_estimators=100, random_state=42)
exo_model.fit(X_train, y_train)

joblib.dump(exo_model, "models/exoplanet_model.pkl")
print("Exoplanet model saved.")

# =========================
# 2. Asteroid Analysis
# =========================
np.random.seed(42)
asteroid_df = pd.DataFrame({
    'orbital_period': np.random.uniform(200, 2000, 100),
    'semi_major_axis': np.random.uniform(1, 5, 100),
    'eccentricity': np.random.uniform(0, 0.3, 100),
    'diameter': np.random.uniform(0.5, 50, 100)
})

X = asteroid_df[['orbital_period', 'semi_major_axis', 'eccentricity']]
y = asteroid_df['diameter']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
asteroid_model = RandomForestRegressor(n_estimators=100, random_state=42)
asteroid_model.fit(X_train, y_train)

joblib.dump(asteroid_model, "models/asteroid_model.pkl")
print("Asteroid model saved.")

# =========================
# 3. Galaxy Classification (small demo)
# =========================
os.makedirs("galaxy_images/train/spiral", exist_ok=True)
os.makedirs("galaxy_images/train/elliptical", exist_ok=True)

# Using tiny demo images (replace with real images if desired)
import requests
from PIL import Image
from io import BytesIO

spiral_url = "https://upload.wikimedia.org/wikipedia/commons/3/30/NGC_1232_%28ESO%29.jpg"
elliptical_url = "https://upload.wikimedia.org/wikipedia/commons/4/43/NGC_2768_-_HST.jpg"

Image.open(BytesIO(requests.get(spiral_url).content)).resize((64,64)).save("galaxy_images/train/spiral/spiral0.jpg")
Image.open(BytesIO(requests.get(elliptical_url).content)).resize((64,64)).save("galaxy_images/train/elliptical/elliptical0.jpg")

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
train_gen = datagen.flow_from_directory(
    'galaxy_images/train', target_size=(64,64),
    batch_size=2, class_mode='categorical', subset='training'
)
val_gen = datagen.flow_from_directory(
    'galaxy_images/train', target_size=(64,64),
    batch_size=2, class_mode='categorical', subset='validation'
)

galaxy_model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])
galaxy_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
galaxy_model.fit(train_gen, validation_data=val_gen, epochs=1)  # 1 epoch demo

galaxy_model.save("models/galaxy_model.h5")
print("Galaxy model saved.")
