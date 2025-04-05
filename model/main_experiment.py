import os
import time
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import classification_report, precision_recall_fscore_support,confusion_matrix
import json
from tensorflow.keras import layers, models
import seaborn as sns

# GPU-Konfiguration
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU gefunden: {gpus[0].name}")
    except RuntimeError as e:
        print(f"GPU-Konfigurationsfehler: {e}")


tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Mixed Precision aktivieren
# Seed für Reproduzierbarkeit
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Globale Konfiguration
DATA_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/data/model_data/npy_files"
OUTPUT_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/models"
BATCH_SIZE = 32
EPOCHS = 26
IMG_SIZE = 224
NUM_CLASSES = 7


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


# Modell-Definitionen (nur ein paar Beispiele - füge weitere nach Bedarf hinzu)
def create_base_model(input_shape, num_classes):
    """Einfaches CNN mit 5 Convolutional Layers und 2 Dense Layers"""
    model = models.Sequential([
        # Block 1: 2 Conv Layers mit 32 Filtern
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2: 2 Conv Layers mit 64 Filtern
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3: 1 Conv Layer mit 128 Filtern
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Fully Connected Layers: 2 Dense Layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model(input_shape, num_classes):
    """Einfaches CNN mit 5 Convolutional Layers und 2 Dense Layers, mit LeakyReLU"""
    model = models.Sequential([
        # Block 1: 2 Conv Layers mit 32 Filtern
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2: 2 Conv Layers mit 64 Filtern
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3: 1 Conv Layer mit 128 Filtern
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Fully Connected Layers: 2 Dense Layers
        layers.Flatten(),
        layers.Dense(256),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_005(input_shape, num_classes):
    """LeakyReLU mit alpha = 0.05"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.LeakyReLU(alpha=0.05),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.05),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.05),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.05),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(128, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.05),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(256),
        layers.LeakyReLU(alpha=0.05),
        layers.Dropout(0.6),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )
    return model

def create_leaky_relu_model_015(input_shape, num_classes):
    """LeakyReLU mit alpha = 0.15"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.LeakyReLU(alpha=0.15),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.15),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.15),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.15),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(128, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.15),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(256),
        layers.LeakyReLU(alpha=0.15),
        layers.Dropout(0.6),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )
    return model


def create_leaky_relu_model_dropout_custom(input_shape, num_classes):
    """CNN mit LeakyReLU, Dropout 0.3 und 0.6"""
    model = models.Sequential([
        # Block 1: 2 Conv Layers mit 32 Filtern
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),  # angepasst

        # Block 2: 2 Conv Layers mit 64 Filtern
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),  # angepasst

        # Block 3: 1 Conv Layer mit 128 Filtern
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),  # angepasst

        # Fully Connected Layers: 2 Dense Layers
        layers.Flatten(),
        layers.Dense(256),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),  # angepasst
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )


    return model

def create_leaky_relu_model_dropout_batchnormalization(input_shape, num_classes):
    """CNN mit LeakyReLU, Dropout 0.3 und 0.6, plus BatchNormalization."""
    model = models.Sequential([
        # Block 1: 2 Conv Layers mit 32 Filtern
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),    # <-- NEU
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),    # <-- NEU
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 2: 2 Conv Layers mit 64 Filtern
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),    # <-- NEU
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),    # <-- NEU
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3: 1 Conv Layer mit 128 Filtern
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),    # <-- NEU
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Fully Connected Layers: 2 Dense Layers
        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),    # <-- NEU
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model

def create_leaky_relu_model_l2_batchnorm(input_shape, num_classes):
    """CNN mit LeakyReLU, Dropout, BatchNormalization und fester L2-Regularisierung (1e-4)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)  # Feste L2-Regularisierung

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),

        layers.Dense(num_classes, activation='softmax')  # Keine Regularisierung nötig hier
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model



def create_leaky_relu_model_l2_3_batchnorm(input_shape, num_classes):
    """CNN mit LeakyReLU, Dropout, BatchNormalization und fester L2-Regularisierung (1e-3)."""
    l2_reg = tf.keras.regularizers.l2(1e-3)  # Feste L2-Regularisierung

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),

        layers.Dense(num_classes, activation='softmax')  # Keine Regularisierung nötig hier
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_5_batchnorm(input_shape, num_classes):
    """CNN mit LeakyReLU, Dropout, BatchNormalization und fester L2-Regularisierung (1e-5)."""
    l2_reg = tf.keras.regularizers.l2(1e-5)  # Feste L2-Regularisierung

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),

        layers.Dense(num_classes, activation='softmax')  # Keine Regularisierung nötig hier
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model

def create_leaky_relu_model_l2_batchnorm_D4_D6(input_shape, num_classes):
    """CNN mit LeakyReLU, BatchNormalization, L2-Regularisierung (1e-4) und Dropout 0.4 (Conv), 0.6 (Dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),  # angehoben

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),  # angehoben

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),  # angehoben

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),  # bleibt

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model

def create_leaky_relu_model_l2_batchnorm_D35_D6(input_shape, num_classes):
    """CNN mit LeakyReLU, BatchNormalization, L2-Regularisierung (1e-4) und Dropout 0.35 (Conv), 0.6 (Dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),  # leicht gesenkt

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),  # bleibt

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_batchnorm_D35_Drop065(input_shape, num_classes):
    """CNN mit LeakyReLU, BatchNormalization, L2-Regularisierung (1e-4), Dropout 0.35 (Conv), 0.65 (Dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.65),  # angepasst von 0.6 auf 0.65

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model

def create_leaky_relu_model_l2_batchnorm_D35_D6_K5(input_shape, num_classes):
    """CNN mit LeakyReLU, BatchNormalization, L2-Regularisierung (1e-4) und Dropout 0.35 (Conv), 0.6 (Dense), 5x5-Kerneln."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (5, 5), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (5, 5), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 2
        layers.Conv2D(64, (5, 5), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (5, 5), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 3
        layers.Conv2D(128, (5, 5), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model

def create_leaky_relu_model_l2_batchnorm_D35_D6_v2(input_shape, num_classes):
    """CNN mit 6 Conv-Layers, LeakyReLU, BatchNorm, L2-Regularisierung (1e-4), Dropout 0.35 (Conv), 0.6 (Dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1 (2x Conv)
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 2 (2x Conv)
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 3 (2x Conv)
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3(input_shape, num_classes):
    """
    CNN wie D35_D6, aber mit zwei zusätzlichen Dense-Layern (256 → 128)
    vor dem finalen Softmax-Layer.
    """
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = tf.keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        # Fully Connected (2 Dense + Softmax)
        layers.Flatten(),
        layers.Dense(256, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.6),

        layers.Dense(128, kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation='softmax')  # Final Output Layer
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )
    return model

def create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3(input_shape, num_classes):
        """
        CNN wie D35_D6_Dense3, aber mit einem zusätzlichen Conv-Block (256 Filter)
        + zwei Dense-Layern vor dem finalen Softmax.
        """
        l2_reg = tf.keras.regularizers.l2(1e-4)

        model = tf.keras.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg, input_shape=input_shape),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.35),

            # Block 2
            layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.35),

            # Block 3
            layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.35),

            # 🆕 Block 4 – zusätzlicher Conv (256 Filter)
            layers.Conv2D(256, (3, 3), padding='same', kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.35),

            # Fully Connected (2 Dense + Softmax)
            layers.Flatten(),
            layers.Dense(256, kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.Dropout(0.6),

            layers.Dense(128, kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.LeakyReLU(alpha=0.1),
            layers.Dropout(0.5),

            layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy'],
            jit_compile=True
        )

        return model

# Modelldictionary - Füge weitere Modelle nach Bedarf hinzu
MODEL_DICT = {
    "create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3": {
        "name": "create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3",
        "description": "LeakyReLU mit BatchNormalization, L2=1e-4, 3 Dense-Layer (256 → 128 → Softmax), Dropout 0.35 nach Conv, 0.6/0.5 nach Dense",
        "create_fn": create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3
    },
    "create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3": {
        "name": "create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3",
        "description": "LeakyReLU mit BatchNormalization, L2=1e-4, 4 Conv-Blöcke (inkl. 256er), 3 Dense-Layer, Dropout 0.35 nach Conv, 0.6/0.5 nach Dense",
        "create_fn": create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3
    }
}


def train_model(model_key):
    """
    Trainiert ein einzelnes Modell anhand des Modellschlüssels

    :param model_key: Schlüssel für das Modell im MODEL_DICT
    """
    if model_key not in MODEL_DICT:
        print(f"Fehler: Modell '{model_key}' nicht gefunden!")
        print(f"Verfügbare Modelle: {', '.join(MODEL_DICT.keys())}")
        return

    model_info = MODEL_DICT[model_key]
    model_name = model_info["name"]
    model_desc = model_info["description"]
    model_fn = model_info["create_fn"]

    print(f"\n=== TRAINING: {model_name} ===")
    print(f"Beschreibung: {model_desc}")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Erstelle Modellordner
    model_dir = os.path.join(OUTPUT_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)

    # Erstelle Visualisierungsordner
    viz_dir = os.path.join(model_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    # Erstelle TensorBoard-Ordner
    tensorboard_dir = os.path.join(model_dir, "tensorboard")
    os.makedirs(tensorboard_dir, exist_ok=True)

    # Erstelle Data Generators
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

    test_generator = DataGenerator(
        x_path=os.path.join(DATA_DIR, 'testX.npy'),
        y_path=os.path.join(DATA_DIR, 'testY.npy'),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(f"Trainingsdaten: {len(train_generator.indices)} Samples")
    print(f"Validierungsdaten: {len(val_generator.indices)} Samples")
    print(f"Testdaten: {len(test_generator.indices)} Samples")

    # Erstelle Modell
    model = model_fn((IMG_SIZE, IMG_SIZE, 3), NUM_CLASSES)

    # Zeige Modellzusammenfassung
    model.summary()
        
    # Callbacks
    checkpoint_path = os.path.join(model_dir, 'best_model.h5')
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=4,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=tensorboard_dir,
            histogram_freq=0,
            write_graph=False,
            update_freq='epoch'
        )
    ]

    # Training starten
    start_time = time.time()

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start_time
    print(f"Training abgeschlossen in {training_time:.2f} Sekunden")

    # Lade bestes Modell
    if os.path.exists(checkpoint_path):
        model = tf.keras.models.load_model(checkpoint_path)

    # Evaluiere auf Testdaten
    print("Evaluiere Modell auf Testdaten...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=1)
    print(f"Test-Accuracy: {test_acc:.4f}")
    print(f"Test-Loss: {test_loss:.4f}")

    # Erstelle Visualisierungen
    # 1. Training und Validation Kurven
    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'training_history.png'), dpi=150)
    plt.close()

    # 2. Modellarchitektur visualisieren
    try:
        tf.keras.utils.plot_model(
            model,
            to_file=os.path.join(viz_dir, 'model_architecture.png'),
            show_shapes=True,
            show_dtype=False,
            show_layer_names=True,
            rankdir='LR',  #  'LR' = Left-Right
            dpi=160
        )
        print("Modellarchitektur wurde visualisiert!")
    except Exception as e:
        print(f"Fehler bei der Visualisierung der Modellarchitektur: {e}")

    # Klassenweise Metriken berechnen
    print("Berechne klassenweise Metriken...")

    # Lade Klassenabbildung
    class_names = np.load(os.path.join(DATA_DIR, 'class_mapping.npy'), allow_pickle=True)
    idx_to_class = {i: name for i, name in enumerate(class_names)}

    # Vorhersagen für Testdaten
    y_true = []
    y_pred = []

    for j in range(len(test_generator)):
        x_batch, y_batch = test_generator[j]
        pred_batch = model.predict(x_batch, verbose=0)

        y_true.extend(np.argmax(y_batch, axis=1))
        y_pred.extend(np.argmax(pred_batch, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Berechne Precision, Recall, F1-Score
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred)

    # Erstelle Klassifikationsbericht
    class_report = classification_report(y_true, y_pred,
                                         target_names=[idx_to_class[i] for i in range(len(precision))],
                                         output_dict=True)

    # 3. Erstelle Visualisierung für klassenweise Metriken
    class_names_list = [idx_to_class[i] for i in range(len(precision))]

    # Precision, Recall, F1-Score Visualisierung
    plt.figure(figsize=(14, 8))
    x = np.arange(len(class_names_list))
    width = 0.25

    plt.bar(x - width, precision, width, label='Precision')
    plt.bar(x, recall, width, label='Recall')
    plt.bar(x + width, f1, width, label='F1-Score')

    plt.xlabel('Hautläsionsklasse')
    plt.ylabel('Score')
    plt.title(f'Klassenweise Metriken - {model_name}')
    plt.xticks(x, class_names_list, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'class_metrics.png'), dpi=300)
    plt.close()

    # 4. Support-Visualisierung (Anzahl der Testdaten pro Klasse)
    plt.figure(figsize=(12, 6))
    plt.bar(class_names_list, support)
    plt.xlabel('Hautläsionsklasse')
    plt.ylabel('Anzahl der Testbilder')
    plt.title(f'Testdatenverteilung - {model_name}')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'class_distribution.png'), dpi=300)
    plt.close()

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names_list,
                yticklabels=class_names_list)

    plt.xlabel("Vorhergesagte Klasse")
    plt.ylabel("Wahre Klasse")
    plt.title(f"Konfusionsmatrix - {model_name}")
    plt.tight_layout()

    conf_matrix_path = os.path.join(viz_dir, 'confusion_matrix.png')
    plt.savefig(conf_matrix_path, dpi=300)
    plt.close()
    print(f"Konfusionsmatrix gespeichert unter: {conf_matrix_path}")


    # Zähle Parameter
    trainable_params = sum(np.prod(w.shape) for w in model.trainable_weights)
    non_trainable_params = sum(np.prod(w.shape) for w in model.non_trainable_weights)
    total_params = trainable_params + non_trainable_params

    print(f"Gesamtparameter: {total_params:,}")
    print(f"Trainierbare Parameter: {trainable_params:,}")
    print(f"Nicht-trainierbare Parameter: {non_trainable_params:,}")

    # Modelldetails als JSON speichern
    # === SICHERER model_details-Block ===
    layers_info = []
    for layer in model.layers:
        try:
            layer_info = {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "input_shape": str(layer.input.shape) if hasattr(layer, "input") else "N/A",
                "output_shape": str(layer.output.shape) if hasattr(layer, "output") else "N/A",
            }

            if isinstance(layer, tf.keras.layers.Conv2D):
                layer_info.update({
                    "filters": layer.filters,
                    "kernel_size": layer.kernel_size,
                    "strides": layer.strides,
                    "padding": layer.padding,
                    "activation": str(layer.activation)
                })

            if isinstance(layer, tf.keras.layers.Dense):
                layer_info.update({
                    "units": layer.units,
                    "activation": str(layer.activation)
                })

            if isinstance(layer, tf.keras.layers.Dropout):
                layer_info.update({
                    "rate": layer.rate
                })

            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer_info.update({
                    "axis": layer.axis,
                    "momentum": layer.momentum
                })

            layers_info.append(layer_info)

        except Exception as e:
            print(f"[WARNUNG] Layer '{layer.name}' konnte nicht verarbeitet werden: {e}")
            layers_info.append({
                "name": layer.name,
                "type": layer.__class__.__name__,
                "info": "Fehler beim Auslesen der Details"
            })

    model_details = {
        "name": model_name,
        "description": model_desc,
        "architecture": {
            "layers": layers_info
        },
        "parameters": {
            "total": int(total_params),
            "trainable": int(trainable_params),
            "non_trainable": int(non_trainable_params)
        },
        "training": {
            "epochs_trained": len(history.history['accuracy']),
            "final_train_accuracy": float(history.history['accuracy'][-1]),
            "final_val_accuracy": float(history.history['val_accuracy'][-1]),
            "best_val_accuracy": float(max(history.history['val_accuracy'])),
            "best_epoch": int(np.argmax(history.history['val_accuracy']) + 1)
        },
        "test": {
            "accuracy": float(test_acc),
            "loss": float(test_loss)
        },
        "performance": {
            "training_time_sec": float(training_time),
            "training_time_min": float(training_time / 60),
            "time_per_epoch": float(training_time / len(history.history['accuracy']))
        },
        "class_metrics": {
            "classes": [idx_to_class[i] for i in range(len(precision))],
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
            "detailed_report": class_report
        },
        "history": {
            key: [float(val) for val in history.history[key]]
            for key in history.history.keys()
        }
    }

    # Speichere alle Modellinformationen
    with open(os.path.join(model_dir, 'model_results.json'), 'w') as f:
        json.dump(model_details, f, indent=4)

    return model, model_details


# Hauptfunktion
if __name__ == "__main__":
    print(f"Verfügbare Modelle: {', '.join(MODEL_DICT.keys())}")

    start_time = time.time()

    for model_to_train in MODEL_DICT.keys():
        print(f"\n=== Training startet für Modell: {model_to_train} ===\n")
        model, results = train_model(model_to_train)
    # Gesamtzeit berechnen
    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nGesamtlaufzeit für alle Modelle: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
