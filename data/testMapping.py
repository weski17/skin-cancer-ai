import numpy as np

path = "C:\\Users\\Wael\\Desktop\\Projekts\\skin-cancer-ai\\data\\model_data\\npy_files\\class_mapping.npy"
data = np.load(path, allow_pickle=True)
print(data)            # zeigt dir den Inhalt
print(type(data))      # zeigt den Typ (z. B. dict oder ndarray)
