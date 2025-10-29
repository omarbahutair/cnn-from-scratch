# try an ANN model
import pickle
import time
from typing import cast
from tensorflow.keras.datasets import mnist
import numpy as np

from main import CNN
from model_names import mnist_cnn_model


def main():
    with open(mnist_cnn_model, "rb") as f:
        model = pickle.load(f)

    if type(model) != CNN:
        print("Model must be CNN")
        return

    model = cast(CNN, model)

    _, (test_images, test_labels) = mnist.load_data()

    correct = 0

    total = 0

    for image, label in zip(test_images, test_labels):
        start = time.time_ns()
        prediction = np.argmax(model.get_output(image))
        end = time.time_ns()

        total += (end - start)

        if label == prediction:
            correct += 1

    print(f'model accuracy: {correct / len(test_labels)}')
    print('Total execution time:', total / 1e9, 's')
    print('Average execution time:', (total / len(test_labels)) / 1e3, 'us')

main()
