import numpy as np
from sklearn.datasets import fetch_openml

cifar = fetch_openml("CIFAR_10", version=1, as_frame=False)
X = (cifar.data / 255.0).astype(np.float32)
labels = cifar.target.astype(int)

np.save("cifar_X.npy", X)
np.save("cifar_labels.npy", labels)
print("sparat", X.shape)