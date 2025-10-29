# Implementation of an ANN
from json.encoder import INFINITY

import numpy as np
from typing import Literal


# Shorthands
# cfg means cost function gradients
# wrt means with respect to
# mse means mean square error
# bce means binary cross-entropy

class ANN:
    def __init__(self, layers_dimensions: np.ndarray,
                 output_activation_function_type: Literal['sigmoid', 'softmax'] = 'sigmoid',
                 cost_function_type: Literal['mse', 'bce', 'cce'] = 'mse'):
        self.layers_dimensions = layers_dimensions
        self.output_activation_function_type = output_activation_function_type
        self.cost_function_type = cost_function_type

        self.weights = []
        for i in range(len(self.layers_dimensions) - 1):
            fan_in = int(layers_dimensions[i])
            fan_out = int(layers_dimensions[i + 1])
            # Draw from a normal distribution centered at 0
            std_dev = np.sqrt(2 / fan_in)
            self.weights.append(np.random.randn(fan_out, fan_in) * std_dev)

        # Initialize biases to small values (or zeros)
        self.biases = [np.zeros(int(layers_dimensions[i])) for i in range(1, len(self.layers_dimensions))]

    def relu(self, activations: np.ndarray) -> np.ndarray:
        return np.maximum(0, activations)

    def sigmoid(self, activations: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-activations))

    def softmax(self, activations: np.ndarray) -> np.ndarray:
        return np.exp(activations - np.max(activations)) / np.sum(np.exp(activations - np.max(activations)))

    def predict(self, input_data: np.ndarray):
        assert input_data.shape == (self.layers_dimensions[0],), f'Input must be of size {self.layers_dimensions[0]}'
        activations = [np.zeros(dimension) for dimension in self.layers_dimensions]
        activations_before_relu = [np.zeros(dimension) for dimension in self.layers_dimensions]
        activations[0] = input_data
        activations_before_relu[0] = input_data

        for i, (activation, weights, biases) in enumerate(zip(activations, self.weights, self.biases)):
            activations[i + 1] = (weights @ activation.reshape(-1, 1) + biases.reshape(-1, 1)).flatten()
            activations_before_relu[i + 1] = (weights @ activation.reshape(-1, 1) + biases.reshape(-1, 1)).flatten()

            if i + 1 != len(self.layers_dimensions) - 1:
                activations[i + 1] = self.relu(activations[i + 1])
            elif self.output_activation_function_type == 'sigmoid':
                activations[i + 1] = self.sigmoid(activations[i + 1])
            elif self.output_activation_function_type == 'softmax':
                activations[i + 1] = self.softmax(activations[i + 1])

        return activations, activations_before_relu

    def get_mse_gradient(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        return 2 / len(output) * (output - ideal_probabilities)

    def get_bce_gradient(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        return (output - ideal_probabilities) / (output * (1 - output))

    def get_cce_gradient(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        return -(ideal_probabilities) / (len(output) * np.clip(output, 1e-15, 1 - 1e-15))

    def get_softmax_gradients(self, softmax_output: np.ndarray):
        return np.diag(softmax_output) - np.outer(softmax_output, softmax_output)

    def get_sigmoid_gradients(self, sigmoid_output):
        return sigmoid_output * (1 - sigmoid_output)

    def get_output_activation_gradient(self, output: np.ndarray):
        if self.output_activation_function_type == 'sigmoid':
            return self.get_sigmoid_gradients(output)
        elif self.output_activation_function_type == 'softmax':
            return self.get_softmax_gradients(output)

        return np.zeros(len(output))

    def get_cfg_wrt_output_activations(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        assert output.shape[0] == ideal_probabilities.shape[
            0], f'Lengths of output and ideal output are not the same {output.shape[0]} != {ideal_probabilities.shape[0]}'

        if self.cost_function_type == 'mse':
            return self.get_mse_gradient(output, ideal_probabilities)
        elif self.cost_function_type == 'bce':
            return self.get_bce_gradient(output, ideal_probabilities)
        elif self.cost_function_type == 'cce':
            return self.get_cce_gradient(output, ideal_probabilities)

        return np.zeros(len(output))

    def get_cfg_wrt_output_neurons(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        assert output.shape[0] == ideal_probabilities.shape[
            0], f'Lengths of output and ideal output are not the same {output.shape[0]} != {ideal_probabilities.shape[0]}'

        if self.cost_function_type == 'cce' and self.output_activation_function_type == 'softmax':
            return output - ideal_probabilities

        cost_function_gradient = self.get_cfg_wrt_output_activations(output, ideal_probabilities)
        output_activation_gradient = self.get_output_activation_gradient(output)

        if self.output_activation_function_type == 'sigmoid':
            return cost_function_gradient * output_activation_gradient
        elif self.output_activation_function_type == 'softmax':
            return (output_activation_gradient.T @ cost_function_gradient.reshape(-1, 1)).flatten()

        return np.zeros(len(output))

    def get_relu_derivative(self, activation_before_relu: np.ndarray):
        return (activation_before_relu > 0).astype(float)

    def fit_sample(self, input_data: np.ndarray, target: np.ndarray):
        prediction, prediction_before_relu = self.predict(input_data)
        cfg_wrt_output_neurons = self.get_cfg_wrt_output_neurons(prediction[-1], target)

        neurons_gradients = [cfg_wrt_output_neurons]
        weights_gradients = []
        biases_gradients = []

        for i in range(len(self.weights) - 1, -1, -1):
            weights = self.weights[i]
            last_layer_neurons_gradients = neurons_gradients[-1].reshape(-1, 1)
            current_layer_activations = prediction[i]
            current_layer_activations_before_relu = prediction_before_relu[i]

            neurons_gradients.append((weights.T @ last_layer_neurons_gradients * self.get_relu_derivative(
                current_layer_activations_before_relu).reshape(-1, 1)).flatten())
            weights_gradients.append(last_layer_neurons_gradients @ current_layer_activations.reshape(1, -1))
            biases_gradients.append(last_layer_neurons_gradients.flatten())

        learning_rate = 0.01

        # for weight, weight_gradient in zip(self.weights, weights_gradients[::-1]):
        self.weights = [a - b * learning_rate for a, b in zip(self.weights, weights_gradients[::-1])]
        self.biases = [a - b * learning_rate for a, b in zip(self.biases, biases_gradients[::-1])]

        return neurons_gradients, weights_gradients[::-1], biases_gradients[::-1]

    def get_mse(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        return 1 / len(output) * np.sum(np.square(output - ideal_probabilities))

    def get_bce(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        return 1 / len(output) * np.sum(
            -(ideal_probabilities * np.log(output) + (1 - ideal_probabilities) * np.log(1 - output)))

    def get_cce(self, output: np.ndarray, ideal_probabilities: np.ndarray):
        error = -1 / len(output) * np.sum(ideal_probabilities * np.log(np.clip(output, 1e-5, None)))

        return error

    def get_average_error(self, sample_data: np.ndarray, target: np.ndarray):
        output = np.array([np.array(self.predict(input_data)[0][-1]) for input_data in sample_data])

        if self.cost_function_type == 'mse':
            return self.get_mse(output, target)
        elif self.cost_function_type == 'bce':
            return self.get_bce(output, target)

        return self.get_cce(output, target)

    def fit(self, dataset: np.ndarray, target: np.ndarray, sample_dataset: np.ndarray = None,
            sample_target: np.ndarray = None, epochs: int = 1000):
        assert dataset.shape[1] == self.layers_dimensions[
            0], f'dataset must have (N, {self.layers_dimensions[0]}) dimensions'
        assert target.shape[1] == self.layers_dimensions[
            -1], f'target must have (N, {self.layers_dimensions[-1]}) dimensions'

        error = INFINITY

        for epoch in range(epochs):
            new_error = self.get_average_error(sample_dataset, sample_target)
            tolerance = 0.01
            if new_error > (error + tolerance):
                print(f'Stopped at {epoch} epochs at error {new_error}')
                break
            else:
                error = new_error

            if epoch % 1 == 0:
                print('Epoch', epoch, new_error)

            for data, t in zip(dataset, target):
                self.fit_sample(data, t)

    def get_output(self, input_data: np.ndarray):
        prediction = self.predict(input_data)[0][-1]

        return prediction
