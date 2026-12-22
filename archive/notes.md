# 📌 Comparison of 10 CNN architectures for the HAM10000 project

| **Variant** | **Change** | **Advantages** | **Disadvantages** |
|-------------|-------------|-------------|--------------|
| **1️⃣ Baseline (5 conv layers, 2 dense layers)** | 5x (3x3 Conv), 2x Dense (512, 256) | ✅ Simple & fast to train  ✅ Good basis for comparison | ❌ Limited feature extraction ❌ May not be enough for complex skin lesions |
| **2️⃣ More convolutional layers (8 conv layers)** | 8x (3x3 Conv), 2x Dense (512, 256) | ✅ Captures deeper features ✅ Can learn more details from images | ❌ Longer training time ❌ Increased risk of overfitting |
| **3️⃣ Larger kernel size (5x5 instead of 3x3)** | 5x (5x5 Conv), 2x Dense (512, 256) | ✅ Captures larger structures ✅ Can detect atypical lesions better | ❌ More parameters (longer training) ❌ Possibly not good for fine details |
| **4️⃣ More filters per convolutional layer** | 5x (3x3 Conv, 64→128→256→512→1024), 2x Dense | ✅ Deeper feature extraction ✅ Better distinction between similar classes | ❌ Very high computational load ❌ Needs a powerful GPU |
| **5️⃣ Batch normalization after every conv layer** | 5x (3x3 Conv + BatchNorm), 2x Dense | ✅ Stabilized training process ✅ Less overfitting | ❌ Higher memory usage ❌ Slightly longer training time |
| **6️⃣ Residual connections (ResNet-like)** | 5x (3x3 Conv) + Skip Connections, 2x Dense | ✅ Prevents vanishing gradients ✅ Can train very deep networks stably | ❌ More complex implementation ❌ Needs a lot of computing power |
| **7️⃣ Alternative pooling strategy (global average pooling instead of max pooling)** | 5x (3x3 Conv), GlobalAvgPooling, 2x Dense | ✅ Reduces the number of parameters ✅ Prevents overfitting | ❌ Less flexibility for smaller features ❌ Can be less accurate on small datasets |
| **8️⃣ More fully connected layers (3 instead of 2 dense layers)** | 5x (3x3 Conv), 3x Dense (512, 256, 128) | ✅ More processing capacity for complex relationships ✅ Can capture small differences better | ❌ Increased risk of overfitting ❌ Longer training time |
| **9️⃣ Higher dropout (from 0.5 to 0.6-0.7)** | 5x (3x3 Conv), 2x Dense (512, 256), Dropout 0.7 | ✅ Less overfitting ✅ Better generalization to new data | ❌ Can slow down learning ❌ Too much dropout can worsen performance |
| **🔟 Best combination (BatchNorm + Dropout + Global Pooling)** | 5x (3x3 Conv + BatchNorm), GlobalAvgPooling, 3x Dense, Dropout 0.6 | ✅ Best balance between stability, overfitting protection & accuracy ✅ Good for large datasets (7,000 images/class) | ❌ Highest complexity ❌ Needs a powerful GPU for efficient training |

# Abbreviations of the skin lesions in the HAM10000 dataset

| Abbreviation | Full name                                  |
|-----------|-------------------------------------------|
| **nv**    | Melanocytic nevus (nevus)                |
| **mel**   | Melanoma                                 |
| **bkl**   | Benign keratosis                         |
| **bcc**   | Basal cell carcinoma                     |
| **akiec** | Actinic keratosis / carcinoma in situ    |
| **vasc**  | Vascular lesion                          |
| **df**    | Dermatofibroma                           |

 EfficientNet-B3 or B4
