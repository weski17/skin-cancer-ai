"""Training and evaluation of a model variant.

Steps for every entry in :data:`skin_cancer.models.MODEL_DICT`:

1. Build the model and train it on ``train``; ``val`` drives the callbacks.
2. Load the best weights (highest ``val_accuracy``) and evaluate once on ``test``.
3. Write figures (history, architecture, class metrics, confusion matrix), TensorBoard logs
   and ``model_results.json`` to ``runs/<name>/``.

Note: ``EarlyStopping`` and ``ReduceLROnPlateau`` monitor ``val_loss``, whereas the
checkpoint monitors ``val_accuracy``.

Importing this module configures the GPU, mixed precision and random seeds.
Inputs: ``data/model_data/npy_files/`` (see ``scripts/prepare_npy.py``).
"""

import os
import time
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import classification_report, precision_recall_fscore_support,confusion_matrix
import json
import seaborn as sns

from skin_cancer.data import DataGenerator
from skin_cancer.models import MODEL_DICT
from skin_cancer.paths import NPY_DIR, RUNS_DIR

# GPU configuration
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU found: {gpus[0].name}")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")

# Enable mixed precision (before the models are built)
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Seed for reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Global configuration. For paths see skin_cancer.paths.
DATA_DIR = str(NPY_DIR)
OUTPUT_DIR = str(RUNS_DIR)
BATCH_SIZE = 32
EPOCHS = 26
IMG_SIZE = 224
NUM_CLASSES = 7


def train_model(model_key):
    """
    Trains a single model identified by its model key.

    :param model_key: key of the model in MODEL_DICT
    :return: ``(best model, result dictionary)``, or ``None`` for an unknown key
    """
    if model_key not in MODEL_DICT:
        print(f"Error: model '{model_key}' not found!")
        print(f"Available models: {', '.join(MODEL_DICT.keys())}")
        return

    model_info = MODEL_DICT[model_key]
    model_name = model_info["name"]
    model_desc = model_info["description"]
    model_fn = model_info["create_fn"]

    print(f"\n=== TRAINING: {model_name} ===")
    print(f"Description: {model_desc}")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Create the model folder
    model_dir = os.path.join(OUTPUT_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)

    # Create the visualization folder
    viz_dir = os.path.join(model_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    # Create the TensorBoard folder
    tensorboard_dir = os.path.join(model_dir, "tensorboard")
    os.makedirs(tensorboard_dir, exist_ok=True)

    # Create the data generators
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

    print(f"Training data: {len(train_generator.indices)} Samples")
    print(f"Validation data: {len(val_generator.indices)} Samples")
    print(f"Test data: {len(test_generator.indices)} Samples")

    # Create the model
    model = model_fn((IMG_SIZE, IMG_SIZE, 3), NUM_CLASSES)

    # Show the model summary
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

    # Start training
    start_time = time.time()

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start_time
    print(f"Training finished in {training_time:.2f} seconds")

    # Load the best model
    if os.path.exists(checkpoint_path):
        model = tf.keras.models.load_model(checkpoint_path)

    # Evaluate on the test data
    print("Evaluating the model on the test data...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=1)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    # Create visualizations
    # 1. Training and validation curves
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

    # 2. Visualize the model architecture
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
        print("Model architecture visualized!")
    except Exception as e:
        print(f"Error while visualizing the model architecture: {e}")

    # Compute per-class metrics
    print("Computing per-class metrics...")

    # Load the class mapping
    class_names = np.load(os.path.join(DATA_DIR, 'class_mapping.npy'), allow_pickle=True)
    idx_to_class = {i: name for i, name in enumerate(class_names)}

    # Predictions for the test data
    y_true = []
    y_pred = []

    for j in range(len(test_generator)):
        x_batch, y_batch = test_generator[j]
        pred_batch = model.predict(x_batch, verbose=0)

        y_true.extend(np.argmax(y_batch, axis=1))
        y_pred.extend(np.argmax(pred_batch, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Compute precision, recall, F1 score
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred)

    # Create the classification report
    class_report = classification_report(y_true, y_pred,
                                         target_names=[idx_to_class[i] for i in range(len(precision))],
                                         output_dict=True)

    # 3. Create the visualization of the per-class metrics
    class_names_list = [idx_to_class[i] for i in range(len(precision))]

    # Precision, recall, F1 score visualization
    plt.figure(figsize=(14, 8))
    x = np.arange(len(class_names_list))
    width = 0.25

    plt.bar(x - width, precision, width, label='Precision')
    plt.bar(x, recall, width, label='Recall')
    plt.bar(x + width, f1, width, label='F1-Score')

    plt.xlabel('Skin lesion class')
    plt.ylabel('Score')
    plt.title(f'Per-class metrics - {model_name}')
    plt.xticks(x, class_names_list, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'class_metrics.png'), dpi=300)
    plt.close()

    # 4. Support visualization (number of test samples per class)
    plt.figure(figsize=(12, 6))
    plt.bar(class_names_list, support)
    plt.xlabel('Skin lesion class')
    plt.ylabel('Number of test images')
    plt.title(f'Test data distribution - {model_name}')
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

    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title(f"Confusion matrix - {model_name}")
    plt.tight_layout()

    conf_matrix_path = os.path.join(viz_dir, 'confusion_matrix.png')
    plt.savefig(conf_matrix_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {conf_matrix_path}")


    # Count parameters
    trainable_params = sum(np.prod(w.shape) for w in model.trainable_weights)
    non_trainable_params = sum(np.prod(w.shape) for w in model.non_trainable_weights)
    total_params = trainable_params + non_trainable_params

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")

    # Save the model details as JSON
    # === SAFE model_details block ===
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
            print(f"[WARNING] Layer '{layer.name}' could not be processed: {e}")
            layers_info.append({
                "name": layer.name,
                "type": layer.__class__.__name__,
                "info": "Error while reading the details"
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

    # Save all model information
    with open(os.path.join(model_dir, 'model_results.json'), 'w') as f:
        json.dump(model_details, f, indent=4)

    return model, model_details


# Main function
def main():
    """Trains all variants in ``MODEL_DICT`` one after another and prints the total runtime."""
    print(f"Available models: {', '.join(MODEL_DICT.keys())}")

    start_time = time.time()

    for model_to_train in MODEL_DICT.keys():
        print(f"\n=== Starting training for model: {model_to_train} ===\n")
        model, results = train_model(model_to_train)
    # Compute the total time
    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nTotal runtime for all models: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
