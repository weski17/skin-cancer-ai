"""CNN-Varianten der Experimente.

Jede Funktion ``create_*(input_shape, num_classes)`` liefert ein kompiliertes Keras-Modell
(Adam, kategorische Kreuzentropie, Metrik Accuracy, XLA über ``jit_compile=True``).
Die Varianten ändern Schritt für Schritt Aktivierung, Dropout, Batch-Normalisierung,
L2-Gewicht, Kernelgröße und Tiefe; welche Variante welchen Ergebnisordner erzeugt hat,
steht in ``docs/EXPERIMENTS.md``.

:data:`MODEL_DICT` legt fest, welche Varianten ``scripts/train.py`` trainiert.
Die mixed-precision-Policy wird nicht hier, sondern in :mod:`skin_cancer.train` gesetzt,
bevor die Modelle gebaut werden.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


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
    CNN wie D35_D6, aber mit einem zusätzlichen Dense-Layer (128) hinter dem
    256er-Layer, also 256 → 128 → Softmax.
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


# Varianten, die ein Trainingslauf der Reihe nach trainiert. Weitere Funktionen aus
# diesem Modul lassen sich hier mit demselben Schema eintragen.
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
