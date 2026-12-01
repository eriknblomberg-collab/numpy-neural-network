import time
import numpy as np
from kod import Layer, Network, relu, relugrad, softmax

# --- Data (laddas från disk) ---
X = np.load("cifar_X.npy")
labels = np.load("cifar_labels.npy")

X_train, X_test = X[:50000], X[50000:]
labels_train, labels_test = labels[:50000], labels[50000:]
Y_train = np.eye(10)[labels_train]

# --- Nätverk: 3072 -> 128 -> 64 -> 10 ---
rng = np.random.default_rng(0)
l1 = Layer(rng.normal(size=(128, 3072)) * np.sqrt(2 / 3072), np.zeros(128), relu, relugrad)
l2 = Layer(rng.normal(size=(64, 128)) * np.sqrt(2 / 128), np.zeros(64), relu, relugrad)
l3 = Layer(rng.normal(size=(10, 64)) * np.sqrt(2 / 64), np.zeros(10), None, None)
net = Network([l1, l2, l3])

print("shape:", X.shape)


# --- Träning ---
eta = 0.01
for epoch in range(3):
    t = time.time()
    total = 0
    for i in range(len(X_train)):
        y_hat = net.forward(X_train[i])
        y = Y_train[i]
        p = softmax(y_hat)
        dz = p - y
        net.backward(dz, eta)
        total += -np.log(p[np.argmax(y)] + 1e-12)
    print(epoch, total / len(X_train), "tid:", round(time.time() - t), "s")

# --- Test ---
rätt = 0
for i in range(len(X_test)):
    if np.argmax(net.forward(X_test[i])) == labels_test[i]:
        rätt += 1
print("accuracy:", rätt / len(X_test))
