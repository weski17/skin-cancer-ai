"""CNN variants used in the experiments.

Every function ``create_*(input_shape, num_classes)`` returns a compiled Keras model
(Adam, categorical cross-entropy, accuracy metric, XLA through ``jit_compile=True``).
The variants change activation, dropout, batch normalization, L2 weight, kernel size and
depth step by step; which variant produced which result folder is listed in
``docs/EXPERIMENTS.md``.

:data:`MODEL_DICT` defines which variants ``scripts/train.py`` trains.
The mixed precision policy is not set here but in :mod:`skin_cancer.train`, before the
models are built.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def create_base_model(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Simple CNN with 5 convolutional layers and 2 dense layers."""
    model = models.Sequential([
        # Block 1: 2 conv layers with 32 filters
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2: 2 conv layers with 64 filters
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3: 1 conv layer with 128 filters
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Fully connected layers: 2 dense layers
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


def create_leaky_relu_model(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Simple CNN with 5 convolutional layers and 2 dense layers, with LeakyReLU."""
    model = models.Sequential([
        # Block 1: 2 conv layers with 32 filters
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2: 2 conv layers with 64 filters
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3: 1 conv layer with 128 filters
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Fully connected layers: 2 dense layers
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


def create_leaky_relu_model_005(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU (alpha = 0.05), dropout 0.3 (conv) and 0.6 (dense)."""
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


def create_leaky_relu_model_015(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU (alpha = 0.15), dropout 0.3 (conv) and 0.6 (dense)."""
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


def create_leaky_relu_model_dropout_custom(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, dropout 0.3 and 0.6."""
    model = models.Sequential([
        # Block 1: 2 conv layers with 32 filters
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 2: 2 conv layers with 64 filters
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3: 1 conv layer with 128 filters
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.LeakyReLU(alpha=0.1),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Fully connected layers: 2 dense layers
        layers.Flatten(),
        layers.Dense(256),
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


def create_leaky_relu_model_dropout_batchnormalization(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, dropout 0.3 and 0.6, plus batch normalization."""
    model = models.Sequential([
        # Block 1: 2 conv layers with 32 filters
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 2: 2 conv layers with 64 filters
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3: 1 conv layer with 128 filters
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Fully connected layers: 2 dense layers
        layers.Flatten(),
        layers.Dense(256),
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


def create_leaky_relu_model_l2_batchnorm(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, dropout, batch normalization and fixed L2 regularization (1e-4)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_3_batchnorm(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, dropout, batch normalization and fixed L2 regularization (1e-3)."""
    l2_reg = tf.keras.regularizers.l2(1e-3)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_5_batchnorm(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, dropout, batch normalization and fixed L2 regularization (1e-5)."""
    l2_reg = tf.keras.regularizers.l2(1e-5)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_batchnorm_D4_D6(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, batch norm, L2 (1e-4), dropout 0.4 (conv) and 0.6 (dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2_reg),
        layers.BatchNormalization(),
        layers.LeakyReLU(alpha=0.1),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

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


def create_leaky_relu_model_l2_batchnorm_D35_D6(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, batch norm, L2 (1e-4), dropout 0.35 (conv) and 0.6 (dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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


def create_leaky_relu_model_l2_batchnorm_D35_Drop065(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with LeakyReLU, batch norm, L2 (1e-4), dropout 0.35 (conv) and 0.65 (dense)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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
        layers.Dropout(0.65),

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )

    return model


def create_leaky_relu_model_l2_batchnorm_D35_D6_K5(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with 5x5 kernels, LeakyReLU, batch norm, L2 (1e-4), dropout 0.35 and 0.6."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (5, 5), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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


def create_leaky_relu_model_l2_batchnorm_D35_D6_v2(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN with 6 conv layers, LeakyReLU, batch norm, L2 (1e-4), dropout 0.35 and 0.6."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential([
        # Block 1 (2x Conv)
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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


def create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN like D35_D6 with an additional dense layer.

    The head is 256 → 128 → softmax.
    """
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = tf.keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
        jit_compile=True
    )
    return model


def create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3(
        input_shape: tuple[int, int, int], num_classes: int
) -> tf.keras.Model:
    """CNN like D35_D6_Dense3 with an additional conv block (256 filters)."""
    l2_reg = tf.keras.regularizers.l2(1e-4)

    model = tf.keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg,
                      input_shape=input_shape),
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

        # Block 4: additional conv layer (256 filters)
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


# Variants that one training run trains one after another. Other functions from this
# module can be added here using the same pattern.
MODEL_DICT = {
    "create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3": {
        "name": "create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3",
        "description": (
            "LeakyReLU with batch normalization, L2=1e-4, 3 dense layers "
            "(256 → 128 → softmax), dropout 0.35 after conv, 0.6/0.5 after dense"
        ),
        "create_fn": create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3
    },
    "create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3": {
        "name": "create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3",
        "description": (
            "LeakyReLU with batch normalization, L2=1e-4, 4 conv blocks "
            "(incl. the 256-filter one), 3 dense layers, dropout 0.35 after conv, "
            "0.6/0.5 after dense"
        ),
        "create_fn": create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3
    }
}
