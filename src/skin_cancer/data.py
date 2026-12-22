"""Batch-Lieferung für große NumPy-Arrays.

Die von ``scripts/prepare_npy.py`` erzeugten Arrays enthalten alle Bilder eines Splits als
``float32`` und passen nicht zwingend in den Speicher. :class:`DataGenerator` öffnet sie
deshalb mit Memory-Mapping und lädt pro Batch nur die benötigten Bilder.
"""

import numpy as np
import tensorflow as tf


class DataGenerator(tf.keras.utils.Sequence):
    """Keras-``Sequence`` über ein Paar aus Bild- und Label-Datei (``.npy``)."""

    def __init__(self, x_path, y_path, batch_size=32, shuffle=True):
        """Öffnet beide Dateien per Memory-Mapping.

        :param x_path: Pfad zur Bild-Datei (``.npy``)
        :param y_path: Pfad zur One-Hot-Label-Datei (``.npy``)
        :param batch_size: Bilder pro Batch
        :param shuffle: Reihenfolge zu Beginn und nach jeder Epoche mischen
        """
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
        """Anzahl der Batches pro Epoche (der letzte darf kleiner sein)."""
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        """Liefert Batch ``index`` als ``(Bilder, Labels)``."""
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        batch_x = np.array([self.x_data[i] for i in batch_indices])
        batch_y = np.array([self.y_data[i] for i in batch_indices])
        return batch_x, batch_y

    def on_epoch_end(self):
        """Mischt die Reihenfolge neu, falls ``shuffle`` gesetzt ist."""
        if self.shuffle:
            np.random.shuffle(self.indices)
