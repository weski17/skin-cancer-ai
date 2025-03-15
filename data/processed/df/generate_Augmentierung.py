from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Einfaches Modell erstellen
model = Sequential([
    Dense(64, activation='relu', input_shape=(10,)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Modell zusammenfassen
model.summary()
