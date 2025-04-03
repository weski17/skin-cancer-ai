import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import itertools
import shutil

# ==== Basisverzeichnis ====
BASE_DIR = "/mnt/c/Users/Wael/Desktop/Projekts/skin-cancer-ai/model/logs"
LOG_DIR = os.path.join(BASE_DIR, "logs")
MODEL_PATH = os.path.join(BASE_DIR, "model.keras")
HISTORY_PNG = os.path.join(BASE_DIR, "training_history.png")
CONFUSION_PNG = os.path.join(BASE_DIR, "confusion_matrix.png")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "class_mapping.npy")

# ==== Aufräumen ====
if os.path.exists(BASE_DIR):
    shutil.rmtree(BASE_DIR)
os.makedirs(LOG_DIR, exist_ok=True)

# ==== Dummy-Daten ====
num_classes = 3
x_train = np.random.rand(500, 32, 32, 3)
y_train = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, 500), num_classes)
x_val = np.random.rand(100, 32, 32, 3)
y_val = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, 100), num_classes)
x_test = np.random.rand(100, 32, 32, 3)
y_test = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, 100), num_classes)

# ==== Modell ====
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(32, 32, 3)),
    tf.keras.layers.Conv2D(16, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ==== TensorBoard Callback ====
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=LOG_DIR, histogram_freq=1, write_graph=True)
file_writer = tf.summary.create_file_writer(LOG_DIR)

# ==== Training ====
start_time = time.time()
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=5,
    batch_size=32,
    callbacks=[tensorboard_callback]
)
training_time = time.time() - start_time
print(f"✅ Training abgeschlossen in {training_time:.2f} Sekunden")

# ==== Modell speichern ====
model.save(MODEL_PATH)
print(f"✅ Modell gespeichert unter: {MODEL_PATH}")

# ==== Evaluation ====
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"📊 Test-Accuracy: {test_acc:.4f} | Test-Loss: {test_loss:.4f}")

# ==== Dummy-Klassen speichern ====
class_names = np.array(['Klasse A', 'Klasse B', 'Klasse C'])
np.save(CLASS_MAP_PATH, class_names)

# ==== Vorhersagen ====
y_pred = model.predict(x_test, verbose=0)
y_true = np.argmax(y_test, axis=1)
y_pred_classes = np.argmax(y_pred, axis=1)

# ==== Globale Metriken ====
precision_macro = precision_score(y_true, y_pred_classes, average='macro')
recall_macro = recall_score(y_true, y_pred_classes, average='macro')
f1_macro = f1_score(y_true, y_pred_classes, average='macro')
top2_acc = np.mean(tf.keras.metrics.top_k_categorical_accuracy(y_test, y_pred, k=2).numpy())

# ==== TensorBoard Scalars ====
with file_writer.as_default():
    tf.summary.scalar("Global/Test_Accuracy", test_acc, step=5)
    tf.summary.scalar("Global/Test_Loss", test_loss, step=5)
    tf.summary.scalar("Global/Precision_macro", precision_macro, step=10)
    tf.summary.scalar("Global/Recall_macro", recall_macro, step=1)
    tf.summary.scalar("Global/F1_macro", f1_macro, step=1)
    tf.summary.scalar("Global/Top_2_Accuracy", top2_acc, step=1)

# ==== Trainingsverlauf speichern & als Bild loggen ====
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(HISTORY_PNG, dpi=150)
plt.close()

img = tf.io.read_file(HISTORY_PNG)
img = tf.image.decode_png(img)
img = tf.expand_dims(img, 0)
with file_writer.as_default():
    tf.summary.image("Training History", img, step=1)

# ==== Konfusionsmatrix speichern & loggen ====
def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots(figsize=(6, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    fmt = 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    return fig

cm = confusion_matrix(y_true, y_pred_classes)
fig_cm = plot_confusion_matrix(cm, class_names)
fig_cm.savefig(CONFUSION_PNG, dpi=150)
plt.close(fig_cm)

cm_img = tf.io.read_file(CONFUSION_PNG)
cm_img = tf.image.decode_png(cm_img)
cm_img = tf.expand_dims(cm_img, 0)
with file_writer.as_default():
    tf.summary.image("Confusion Matrix", cm_img, step=1)

print("\n✅ Alles erfolgreich gespeichert.")
print("📁 Verzeichnis:", BASE_DIR)
print("📊 Starte TensorBoard mit:\n\ntensorboard --logdir=model/logs\n")
