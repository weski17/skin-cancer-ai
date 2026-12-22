import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os
import time

# Set TensorFlow to use the GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use the first GPU

# Set the memory limit for TensorFlow (important with limited VRAM)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU found: {gpus[0].name}")
        print("GPU memory growth enabled (dynamic memory allocation)")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")
        print("Using the default GPU configuration")

# Paths to the data - WSL-compatible paths
DATA_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/data/model_data/npy_files"
MODEL_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/models"
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"Using data directory: {DATA_DIR}")
print(f"Using model directory: {MODEL_DIR}")

# Configuration
BATCH_SIZE = 32
EPOCHS = 20
IMG_SIZE = 224
NUM_CLASSES = 7  # Number of skin cancer classes


# Data generator class for memory-efficient training
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, x_path, y_path, batch_size=32, shuffle=True):
        """
        Data generator for large NumPy arrays with memory mapping

        :param x_path: path to the X file (.npy)
        :param y_path: path to the y file (.npy)
        :param batch_size: batch size
        :param shuffle: whether the data should be shuffled
        """
        self.x_path = x_path
        self.y_path = y_path
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Load only the array information, not the data itself
        self.x_data = np.load(x_path, mmap_mode='r')
        self.y_data = np.load(y_path, mmap_mode='r')

        self.indices = np.arange(len(self.x_data))
        self.on_epoch_end()

    def __len__(self):
        """Number of batches per epoch"""
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        """Generates one batch"""
        # Indices for this batch
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]

        # Load the data for this batch
        batch_x = np.array([self.x_data[i] for i in batch_indices])
        batch_y = np.array([self.y_data[i] for i in batch_indices])

        return batch_x, batch_y

    def on_epoch_end(self):
        """Called at the end of every epoch"""
        if self.shuffle:
            np.random.shuffle(self.indices)


# Create a smaller CNN model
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

        # IMPORTANT: additional max pooling layer to shrink the feature map
        layers.MaxPooling2D((2, 2)),

        # Flatten and dense layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),  # Smaller dense layer
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),  # Smaller dense layer
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Callbacks for training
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


# Main function
def main():
    print("=== SKIN CANCER CLASSIFICATION WITH CNN ===")
    print(f"TensorFlow version: {tf.__version__}")

    # GPU check
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        print(f"GPU available: {physical_devices}")

        # Print GPU info
        import subprocess
        try:
            result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE)
            print("GPU information:")
            print(result.stdout.decode('utf-8'))
        except:
            print("Could not run nvidia-smi")
    else:
        print("No GPU found, using CPU")

    print("Loading class information...")
    class_mapping = np.load(os.path.join(DATA_DIR, 'class_mapping.npy'))
    print(f"Classes: {', '.join(class_mapping)}")

    # Create the data generators
    print("Creating data generators...")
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

    # Create the model
    print(f"Creating model for input shape ({IMG_SIZE}, {IMG_SIZE}, 3) and {NUM_CLASSES} classes...")
    model = create_model((IMG_SIZE, IMG_SIZE, 3), NUM_CLASSES)
    model.summary()

    # Callbacks
    callbacks = get_callbacks(MODEL_DIR)

    # Start training
    print("Starting training...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Visualize the training history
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

    # Save the model
    model_path = os.path.join(MODEL_DIR, 'final_model.h5')
    model.save(model_path)
    print(f"Model saved to: {model_path}")

    # Test evaluation
    print("Creating the test generator for evaluation...")
    test_generator = DataGenerator(
        x_path=os.path.join(DATA_DIR, 'testX.npy'),
        y_path=os.path.join(DATA_DIR, 'testY.npy'),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Evaluate on the test data
    print("Evaluating the model on the test data...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=1)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    print("=== TRAINING FINISHED ===")


if __name__ == "__main__":
    main()