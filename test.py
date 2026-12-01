import numpy as np
from sklearn.datasets import fetch_openml
from kod import Layer, Network, relu, relugrad, softmax

mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X = mnist.data / 255.0
labels = mnist.target.astype(int)

X_train, X_test = X[:60000], X[60000:]
labels_train, labels_test = labels[:60000], labels[60000:]
Y_train = np.eye(10)[labels_train]


rng = np.random.default_rng(0)
l1 = Layer(rng.normal(size=(128, 784)) * np.sqrt(2 / 784), np.zeros(128), relu, relugrad)
l2 = Layer(rng.normal(size=(64, 128)) * np.sqrt(2 / 128), np.zeros(64), relu, relugrad)
l3 = Layer(rng.normal(size=(10, 64)) * np.sqrt(2 / 64), np.zeros(10), None, None)
net = Network([l1, l2, l3])

eta = 0.01
for epoch in range(10):
    total = 0
    for i in range(len(X_train)):
        y_hat = net.forward(X_train[i])
        y = Y_train[i]
        p = softmax(y_hat)
        dz = p - y
        net.backward(dz, eta)
        total += -np.log(p[np.argmax(y)] + 1e-12)
    print(epoch, total / len(X_train))

rätt = 0
for i in range(len(X_test)):
    gissning = np.argmax(net.forward(X_test[i]))
    if gissning == labels_test[i]:
        rätt += 1
print("accuracy:", rätt / len(X_test))