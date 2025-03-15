import numpy as np
import matplotlib.pyplot as plt


def load_data():
    """
    Lädt die Trainings-, Validierungs- und Testdaten aus `.npy`-Dateien.

    @return: Ein Tuple mit den geladenen Arrays:
        - X_train, y_train: Trainingsdaten und zugehörige Labels
        - X_val, y_val: Validierungsdaten und zugehörige Labels
        - X_test, y_test: Testdaten und zugehörige Labels
    """
    X_train = np.load("train_X.npy")
    y_train = np.load("train_y.npy")

    X_val = np.load("validate_X.npy")
    y_val = np.load("validate_y.npy")

    X_test = np.load("test_X.npy")
    y_test = np.load("test_y.npy")

    return X_train, y_train, X_val, y_val, X_test, y_test


def check_shapes(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Gibt die Shape-Informationen der geladenen Datensätze aus.

    @param X_train: Trainingsbilder
    @param y_train: Trainingslabels
    @param X_val: Validierungsbilder
    @param y_val: Validierungslabels
    @param X_test: Testbilder
    @param y_test: Testlabels
    """
    print(f"🔹 Trainingsdaten: {X_train.shape}, Labels: {y_train.shape}")
    print(f"🔹 Validierungsdaten: {X_val.shape}, Labels: {y_val.shape}")
    print(f"🔹 Testdaten: {X_test.shape}, Labels: {y_test.shape}")


def check_normalization(X_train, X_val, X_test):
    """
    Prüft, ob die Pixelwerte normalisiert sind (zwischen 0.0 und 1.0).

    @param X_train: Trainingsbilder
    @param X_val: Validierungsbilder
    @param X_test: Testbilder
    """
    print("\n🔎 Normalisierung prüfen:")
    print(f"Train Min-Wert: {X_train.min()}, Max-Wert: {X_train.max()}")
    print(f"Validate Min-Wert: {X_val.min()}, Max-Wert: {X_val.max()}")
    print(f"Test Min-Wert: {X_test.min()}, Max-Wert: {X_test.max()}")


def show_random_image(X_train):
    """
    Zeigt ein zufälliges Bild aus dem Trainingsdatensatz an.

    @param X_train: Trainingsbilder
    """
    index = np.random.randint(0, X_train.shape[0])
    sample_image = X_train[index]

    plt.imshow(sample_image, cmap="gray")  # Falls Graustufenbild, cmap anpassen
    plt.title(f"Beispielbild aus `train_X.npy` (Index {index})")
    plt.axis("off")
    plt.show()


# 📌 Hauptprogramm: Daten laden und analysieren
if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    check_shapes(X_train, y_train, X_val, y_val, X_test, y_test)
    check_normalization(X_train, X_val, X_test)
    show_random_image(X_train)
