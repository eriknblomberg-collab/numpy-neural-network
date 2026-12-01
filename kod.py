import numpy as np

def relu(z):
    return np.maximum(0, z)

def mse(y, y_hat):
    return np.mean((y - y_hat)**2)

def relugrad(z):
    return (z > 0).astype(float)

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)

class Layer:
    def __init__(self, weights, bias, activation=None, activation_grad=None):
        self.weights = weights
        self.bias = bias
        self.activation = activation
        self.activation_grad = activation_grad
        self.x = None
        self.z = None

    def forward(self, x):
        self.x = x
        self.z = self.weights @ x + self.bias
        if self.activation is None:
            return self.z
        return self.activation(self.z)

    def backward(self, dh, eta):
        if self.activation_grad is None:
            dz = dh
        else:
            dz = dh * self.activation_grad(self.z)
        dx = self.weights.T @ dz
        dW = np.outer(dz, self.x)
        db = dz
        self.weights = self.weights - eta * dW
        self.bias = self.bias - eta * db
        return dx

class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dh, eta):
        for layer in reversed(self.layers):
            dh = layer.backward(dh, eta)




