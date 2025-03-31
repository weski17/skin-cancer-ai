import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import time
from datetime import datetime
from sklearn.metrics import classification_report, precision_recall_fscore_support
import json
from pathlib import Path
import tensorflow.keras.backend as K

# GPU-Konfiguration
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU gefunden: {gpus[0].name}")
    except RuntimeError as e:
        print(f"GPU-Konfigurationsfehler: {e}")

# Mixed Precision aktivieren
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Seed für Reproduzierbarkeit
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# Basiskonfiguration
class CNNConfig:
    # Pfade
    DATA_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/data/model_data/npy_files"
    BASE_OUTPUT_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/models"

    # Trainingskonfiguration
    BATCH_SIZE = 32
    EPOCHS = 28
    IMG_SIZE = 224
    NUM_CLASSES = 7

    def __init__(self, variant_name, variant_description=""):
        self.variant_name = variant_name
        self.variant_description = variant_description
        self.model_dir = os.path.join(self.BASE_OUTPUT_DIR, variant_name)
        self.tensorboard_dir = os.path.join(self.model_dir, "tensorboard")

        # Verzeichnisse erstellen
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.tensorboard_dir, exist_ok=True)

    def get_data_generators(self):
        """Erstellt die Data Generators für Training, Validierung und Test"""
        train_generator = DataGenerator(
            x_path=os.path.join(self.DATA_DIR, 'trainX.npy'),
            y_path=os.path.join(self.DATA_DIR, 'trainY.npy'),
            batch_size=self.BATCH_SIZE,
            shuffle=True
        )

        val_generator = DataGenerator(
            x_path=os.path.join(self.DATA_DIR, 'valX.npy'),
            y_path=os.path.join(self.DATA_DIR, 'valY.npy'),
            batch_size=self.BATCH_SIZE,
            shuffle=False
        )

        test_generator = DataGenerator(
            x_path=os.path.join(self.DATA_DIR, 'testX.npy'),
            y_path=os.path.join(self.DATA_DIR, 'testY.npy'),
            batch_size=self.BATCH_SIZE,
            shuffle=False
        )

        return train_generator, val_generator, test_generator

    def get_callbacks(self):
        """Erstellt die Callbacks für das Training"""
        checkpoint_path = os.path.join(self.model_dir, 'best_model.h5')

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
                patience=6,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-6
            ),
            keras.callbacks.TensorBoard(
                log_dir=self.tensorboard_dir,
                histogram_freq=1,
                write_graph=True,
                update_freq='epoch'
            )
        ]

    def load_class_mapping(self):
        """Lädt das Klassen-Mapping"""
        return np.load(os.path.join(self.DATA_DIR, 'class_mapping.npy'), allow_pickle=True)

    def save_results(self, training_time, test_acc, test_loss, history):
        """Speichert die Trainingsergebnisse"""
        # Textdatei mit Basisergebnissen
        with open(os.path.join(self.model_dir, 'results.txt'), 'w') as f:
            f.write(f"Modell: {self.variant_name}\n")
            f.write(f"Beschreibung: {self.variant_description}\n")
            f.write(f"Trainingszeit: {training_time:.2f} Sekunden\n")
            f.write(f"Test-Accuracy: {test_acc:.4f}\n")
            f.write(f"Test-Loss: {test_loss:.4f}\n")
            f.write(f"Trainierte Epochen: {len(history.history['accuracy'])}\n")
            f.write(f"Beste Validierungs-Accuracy: {max(history.history['val_accuracy']):.4f}\n")

        # JSON mit vollständigem Trainingsverlauf
        with open(os.path.join(self.model_dir, 'history.json'), 'w') as f:
            history_dict = {k: [float(val) for val in v] for k, v in history.history.items()}
            json.dump(history_dict, f, indent=4)

    def visualize_training_history(self, history):
        """Visualisiert den Trainingsverlauf"""
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'])
        plt.plot(history.history['val_accuracy'])
        plt.title(f'Model Accuracy - {self.variant_name}')
        plt.ylabel('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='lower right')

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'])
        plt.plot(history.history['val_loss'])
        plt.title(f'Model Loss - {self.variant_name}')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='upper right')

        plt.tight_layout()
        plt.savefig(os.path.join(self.model_dir, 'training_history.png'))
        plt.close()


# Data Generator Klasse
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, x_path, y_path, batch_size=32, shuffle=True):
        self.x_path = x_path
        self.y_path = y_path
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Memory-Mapping für große Dateien
        self.x_data = np.load(x_path, mmap_mode='r')
        self.y_data = np.load(y_path, mmap_mode='r')

        self.indices = np.arange(len(self.x_data))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        batch_x = np.array([self.x_data[i] for i in batch_indices])
        batch_y = np.array([self.y_data[i] for i in batch_indices])
        return batch_x, batch_y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# Basis-Trainingslogik
def train_and_evaluate(config, create_model_fn):
    """
    Trainiert und evaluiert ein Modell basierend auf der gegebenen Konfiguration

    :param config: CNNConfig-Objekt mit allen nötigen Einstellungen
    :param create_model_fn: Funktion, die das Modell erstellt
    :return: (model, history, test_acc, test_loss, training_time)
    """
    print(f"\n=== TRAINING: {config.variant_name} ===")
    print(f"Beschreibung: {config.variant_description}")

    # GPU-Check
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        print(f"GPU verfügbar: {physical_devices}")
    else:
        print("Keine GPU gefunden, verwende CPU")

    # Data Generators
    train_generator, val_generator, test_generator = config.get_data_generators()
    print(f"Trainingsdaten: {len(train_generator.indices)} Samples")
    print(f"Validierungsdaten: {len(val_generator.indices)} Samples")
    print(f"Testdaten: {len(test_generator.indices)} Samples")

    # Modell erstellen
    model = create_model_fn((config.IMG_SIZE, config.IMG_SIZE, 3), config.NUM_CLASSES)
    model.summary()

    # Parameter zählen
    trainable_params = np.sum([K.count_params(w) for w in model.trainable_weights])
    non_trainable_params = np.sum([K.count_params(w) for w in model.non_trainable_weights])
    total_params = trainable_params + non_trainable_params

    print(f"Trainierbare Parameter: {trainable_params:,}")
    print(f"Nicht-trainierbare Parameter: {non_trainable_params:,}")
    print(f"Gesamtanzahl Parameter: {total_params:,}")

    # Training
    callbacks = config.get_callbacks()

    start_time = time.time()

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time
    print(f"Training abgeschlossen in {training_time:.2f} Sekunden")

    # Visualisierung
    config.visualize_training_history(history)

    # Bestes Modell laden
    best_model_path = os.path.join(config.model_dir, 'best_model.h5')
    if os.path.exists(best_model_path):
        print("Lade bestes Modell aus Checkpoint...")
        model = keras.models.load_model(best_model_path)

    # Evaluation
    print("Evaluiere Modell auf Testdaten...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=1)
    print(f"Test-Accuracy: {test_acc:.4f}")
    print(f"Test-Loss: {test_loss:.4f}")

    # Ergebnisse speichern
    config.save_results(training_time, test_acc, test_loss, history)

    # Modellgröße speichern
    with open(os.path.join(config.model_dir, 'model_info.txt'), 'w') as f:
        f.write(f"Trainierbare Parameter: {trainable_params:,}\n")
        f.write(f"Nicht-trainierbare Parameter: {non_trainable_params:,}\n")
        f.write(f"Gesamtanzahl Parameter: {total_params:,}\n")

    print(f"=== TRAINING ABGESCHLOSSEN: {config.variant_name} ===")

    return model, history, test_acc, test_loss, training_time