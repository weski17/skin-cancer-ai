# Skin Cancer Classification CNN

A deep learning project for automated classification of skin lesions using Convolutional Neural Networks.

## Overview

This project implements a CNN-based approach to classify dermatological images into seven different skin cancer and skin condition categories. The model is designed to help with early detection and classification of skin lesions, potentially improving diagnostic accuracy and speed.

## Dataset

The model is trained on a balanced dataset derived from the HAM10000 dataset (Human Against Machine with 10000 training images). The dataset includes the following classes:

- **akiec**: Actinic Keratoses and Intraepithelial Carcinoma
- **bcc**: Basal Cell Carcinoma
- **bkl**: Benign Keratosis-like Lesions
- **df**: Dermatofibroma
- **mel**: Melanoma
- **nv**: Melanocytic Nevi
- **vasc**: Vascular Lesions

Each class contains 4,081 balanced images (achieved through augmentation), split into:
- 70% (2,857 images) for training
- 15% (612 images) for validation
- 15% (612 images) for testing

## Model Architecture

The model architecture consists of:

- **Convolutional layers**: 6 convolutional layers organized in 3 blocks
- **Batch normalization**: Applied after each convolution to stabilize training
- **Pooling layers**: Max pooling to reduce spatial dimensions
- **Dropout layers**: To prevent overfitting
- **Dense layers**: 2 fully connected layers followed by the output layer

The model has approximately 6.7 million parameters and is designed to run efficiently on GPUs with limited VRAM (tested on NVIDIA GTX 1060 6GB).

## Implementation Details

- **Framework**: TensorFlow 2.x / Keras
- **Input size**: 224×224×3 (RGB images)
- **Memory optimization**: Uses data generators with memory mapping to handle large datasets efficiently
- **Regularization**: Dropout and batch normalization to prevent overfitting
- **Training strategy**: Early stopping, learning rate reduction, and model checkpointing

## Performance

The model was trained for 20 epochs (with early stopping) and achieves:
- Training accuracy: ~X%
- Validation accuracy: ~Y%
- Test accuracy: ~Z%

A detailed confusion matrix and classification report are generated to evaluate performance across all classes.

## Project Structure

```
skin-cancer-ai/
├── data/
│   ├── balanced_4081_augmented/    # Balanced dataset with 4081 images per class
│   └── model_data/                 # Preprocessed data
│       ├── npy_files/              # Numpy arrays for training
│       ├── train/                  # Training split
│       ├── validate/               # Validation split
│       └── test/                   # Test split
├── models/                         # Saved models and checkpoints
├── train_skin_cancer_cnn.py        # Training script
└── README.md                       # This file
```

## How to Run

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- CUDA and cuDNN (for GPU acceleration)
- NumPy, Matplotlib, Pandas, scikit-learn

### Setup Environment

```bash
# Create virtual environment
python -m venv skin-env
source skin-env/bin/activate  # On Windows: skin-env\Scripts\activate

# Install dependencies
pip install tensorflow numpy pandas matplotlib scikit-learn
```

### Training

```bash
python train_skin_cancer_cnn.py
```

This will:
1. Load and preprocess the dataset
2. Build and compile the CNN model
3. Train the model with GPU acceleration
4. Evaluate model performance
5. Save the trained model weights

## Future Work

- Implement transfer learning with pre-trained models (ResNet, EfficientNet)
- Add explainability features (GradCAM, LIME)
- Develop a web interface for inference on new images
- Explore ensemble methods to improve performance

## License

[Include appropriate license information]

## Acknowledgments

- [HAM10000 dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
- [References to relevant research papers]