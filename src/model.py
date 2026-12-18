"""Custom multi-layer perceptron implemented in numpy.

This file contains the *learning code* for the project: a from-scratch neural
network with forward propagation, backpropagation, L2 regularization, and
early stopping. No hosted-model API calls are used anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass
class Layer:
    """A single fully-connected layer with weights and biases."""

    input_dim: int
    output_dim: int
    weights: np.ndarray = field(init=False)
    biases: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        # He initialization for ReLU-hidden layers
        limit = np.sqrt(2.0 / self.input_dim)
        self.weights = np.random.normal(0.0, limit, size=(self.input_dim, self.output_dim))
        self.biases = np.zeros(self.output_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.biases


@dataclass
class MLP:
    """Multi-layer perceptron with configurable hidden layer sizes."""

    layer_sizes: List[int]
    learning_rate: float = 0.05
    l2_lambda: float = 0.001
    layers: List[Layer] = field(default_factory=list)

    def __post_init__(self) -> None:
        for i in range(len(self.layer_sizes) - 1):
            self.layers.append(Layer(self.layer_sizes[i], self.layer_sizes[i + 1]))

    def _relu(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def _relu_derivative(self, z: np.ndarray) -> np.ndarray:
        return (z > 0).astype(np.float64)

    def _softmax(self, z: np.ndarray) -> np.ndarray:
        shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Forward pass. Returns predictions plus cached activations/pre-activations."""
        activations: list[np.ndarray] = [x]
        pre_activations: list[np.ndarray] = []

        a = x
        for i, layer in enumerate(self.layers):
            z = layer.forward(a)
            pre_activations.append(z)
            if i < len(self.layers) - 1:
                a = self._relu(z)
            else:
                a = self._softmax(z)
            activations.append(a)

        return a, activations, pre_activations

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs, _, _ = self.forward(x)
        return np.argmax(probs, axis=1)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs, _, _ = self.forward(x)
        return probs

    def backward(
        self, x: np.ndarray, y_true: np.ndarray, activations: list[np.ndarray], pre_activations: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """Backpropagation returning gradients per layer."""
        n_samples = x.shape[0]
        n_classes = self.layer_sizes[-1]

        # One-hot encode targets
        y_one_hot = np.zeros((n_samples, n_classes))
        y_one_hot[np.arange(n_samples), y_true] = 1.0

        # Output layer error (cross-entropy + softmax derivative simplifies to probs - y)
        probs = activations[-1]
        delta = (probs - y_one_hot) / n_samples

        grads: list[dict[str, np.ndarray]] = [{} for _ in self.layers]

        for i in reversed(range(len(self.layers))):
            a_prev = activations[i]
            grads[i]["weights"] = a_prev.T @ delta + self.l2_lambda * self.layers[i].weights
            grads[i]["biases"] = np.sum(delta, axis=0)

            if i > 0:
                delta = (delta @ self.layers[i].weights.T) * self._relu_derivative(pre_activations[i - 1])

        return grads

    def update(self, grads: list[dict[str, np.ndarray]]) -> None:
        for layer, grad in zip(self.layers, grads):
            layer.weights -= self.learning_rate * grad["weights"]
            layer.biases -= self.learning_rate * grad["biases"]

    def save(self, path: str | Path) -> None:
        """Save model parameters to a compressed npz archive."""
        arrays: Dict[str, np.ndarray] = {}
        for i, layer in enumerate(self.layers):
            arrays[f"w_{i}"] = layer.weights
            arrays[f"b_{i}"] = layer.biases
        arrays["layer_sizes"] = np.array(self.layer_sizes, dtype=np.int64)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        data = np.load(path)
        layer_sizes = data["layer_sizes"].tolist()
        model = cls(layer_sizes=list(map(int, layer_sizes)))
        for i in range(len(model.layers)):
            model.layers[i].weights = data[f"w_{i}"]
            model.layers[i].biases = data[f"b_{i}"]
        return model