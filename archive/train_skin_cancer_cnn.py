import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os
import time

# Setze TensorFlow auf GPU-Nutzung
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Verwende die erste GPU

# Memory Limit für TensorFlow setzen (wichtig für begrenzte VRAM)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Memory Growth aktivieren
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU gefunden: {gpus[0].name}")
        print("GPU-Speicherwachstum aktiviert (dynamische Speicherzuweisung)")
    except RuntimeError as e:
        print(f"GPU-Konfigurationsfehler: {e}")
        print("Verwende Standard-GPU-Konfiguration")

# Pfade zu den Daten - WSL-kompatible Pfade
DATA_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/data/model_data/npy_files"
MODEL_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/models"
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"Verwende Datenverzeichnis: {DATA_DIR}")
print(f"Verwende Modellverzeichnis: {MODEL_DIR}")

# Konfiguration
BATCH_SIZE = 32
EPOCHS = 20
IMG_SIZE = 224
NUM_CLASSES = 7  # Anzahl der Hautkrebs-Klassen


# Data Generator Klasse für Memory-effizientes Training
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, x_path, y_path, batch_size=32, shuffle=True):
        """
        Data Generator für große NumPy-Arrays mit Memory-Mapping

        :param x_path: Pfad zur X-Datei (.npy)
        :param y_path: Pfad zur y-Datei (.npy)
        :param batch_size: Batch-Größe
        :param shuffle: Ob die Daten gemischt werden sollen
        """
        self.x_path = x_path
        self.y_path = y_path
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Lade nur die Array-Informationen, nicht die Daten selbst
        self.x_data = np.load(x_path, mmap_mode='r')
        self.y_data = np.load(y_path, mmap_mode='r')

        self.indices = np.arange(len(self.x_data))
        self.on_epoch_end()

    def __len__(self):
        """Anzahl der Batches pro Epoch"""
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        """Generiert einen Batch"""
        # Indices für diesen Batch
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]

        # Lade Daten für diesen Batch
        batch_x = np.array([self.x_data[i] for i in batch_indices])
        batch_y = np.array([self.y_data[i] for i in batch_indices])

        return batch_x, batch_y

    def on_epoch_end(self):
        """Wird am Ende jeder Epoch aufgerufen"""
        if self.shuffle:
            np.random.shuffle(self.indices)


# Erstellen eines kleineren CNN-Modells
def create_model(input_shape, num_classes):
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # WICHTIG: Zusätzlicher MaxPooling Layer, um die Feature Map zu verkleinern
        layers.MaxPooling2D((2, 2)),

        # Flatten und Dense Layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),  # Kleinere Dense Layer
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),  # Kleinere Dense Layer
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    # Kompilieren
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Callbacks für das Training
def get_callbacks(model_dir):
    checkpoint_path = os.path.join(model_dir, 'best_model.h5')

    return [
        keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            verbose=1,
            save_best_only=True,
            mode='max'
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
    ]


# Hauptfunktion
def main():
    print("=== HAUTKREBS-KLASSIFIKATION MIT CNN ===")
    print(f"TensorFlow Version: {tf.__version__}")

    # GPU-Check
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        print(f"GPU verfügbar: {physical_devices}")

        # GPU-Info ausgeben
        import subprocess
        try:
            result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE)
            print("GPU-Informationen:")
            print(result.stdout.decode('utf-8'))
        except:
            print("Konnte nvidia-smi nicht ausführen")
    else:
        print("Keine GPU gefunden, verwende CPU")

    print("Lade Klasseninformationen...")
    class_mapping = np.load(os.path.join(DATA_DIR, 'class_mapping.npy'))
    print(f"Klassen: {', '.join(class_mapping)}")

    # Erstelle Data Generators
    print("Erstelle Data Generators...")
    train_generator = DataGenerator(
        x_path=os.path.join(DATA_DIR, 'trainX.npy'),
        y_path=os.path.join(DATA_DIR, 'trainY.npy'),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_generator = DataGenerator(
        x_path=os.path.join(DATA_DIR, 'valX.npy'),
        y_path=os.path.join(DATA_DIR, 'valY.npy'),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Erstelle Modell
    print(f"Erstelle Modell für Input-Shape ({IMG_SIZE}, {IMG_SIZE}, 3) und {NUM_CLASSES} Klassen...")
    model = create_model((IMG_SIZE, IMG_SIZE, 3), NUM_CLASSES)
    model.summary()

    # Callbacks
    callbacks = get_callbacks(MODEL_DIR)

    # Training starten
    print("Starte Training...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Trainingsverlauf visualisieren
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'))
    plt.show()

    # Modell speichern
    model_path = os.path.join(MODEL_DIR, 'final_model.h5')
    model.save(model_path)
    print(f"Modell gespeichert unter: {model_path}")

    # Test-Evaluation
    print("Erstelle Test Generator für Evaluation...")
    test_generator = DataGenerator(
        x_path=os.path.join(DATA_DIR, 'testX.npy'),
        y_path=os.path.join(DATA_DIR, 'testY.npy'),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Evaluiere auf Testdaten
    print("Evaluiere Modell auf Testdaten...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=1)
    print(f"Test-Accuracy: {test_acc:.4f}")
    print(f"Test-Loss: {test_loss:.4f}")

    print("=== TRAINING ABGESCHLOSSEN ===")


if __name__ == "__main__":
    main()