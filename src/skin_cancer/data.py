"""Batch delivery for large NumPy arrays.

The arrays produced by ``scripts/prepare_npy.py`` contain all images of a split as ``float32``
and do not necessarily fit into memory. :class:`DataGenerator` therefore opens them with
memory mapping and loads only the images needed for each batch.
"""

import numpy as np
import tensorflow as tf


class DataGenerator(tf.keras.utils.Sequence):
    """Keras ``Sequence`` over a pair of image and label files (``.npy``)."""

    def __init__(self, x_path: str, y_path: str, batch_size: int = 32,
                 shuffle: bool = True) -> None:
        """Opens both files with memory mapping.

        :param x_path: path to the image file (``.npy``)
        :param y_path: path to the one-hot label file (``.npy``)
        :param batch_size: images per batch
        :param shuffle: shuffle the order at the start and after every epoch
        """
        self.x_path = x_path
        self.y_path = y_path
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.x_data = np.load(x_path, mmap_mode='r')
        self.y_data = np.load(y_path, mmap_mode='r')

        self.indices = np.arange(len(self.x_data))
        self.on_epoch_end()

    def __len__(self) -> int:
        """Number of batches per epoch (the last one may be smaller)."""
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns batch ``index`` as ``(images, labels)``."""
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        batch_x = np.array([self.x_data[i] for i in batch_indices])
        batch_y = np.array([self.y_data[i] for i in batch_indices])
        return batch_x, batch_y

    def on_epoch_end(self) -> None:
        """Reshuffles the order if ``shuffle`` is set."""
        if self.shuffle:
            np.random.shuffle(self.indices)
