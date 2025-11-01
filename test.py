# try an ANN model
import pickle
import time
from typing import cast

from keras.src.saving import load_model
from tensorflow.keras.datasets import mnist
import numpy as np

from main import CNN
from model_names import mnist_cnn_model, mnist_cnn_model_convolve


def main():
    with open(mnist_cnn_model_convolve, "rb") as f:
        model = pickle.load(f)

    if type(model) != CNN:
        print("Model must be CNN")
        return

    model = cast(CNN, model)
    keras_model = load_model('mnist_keras_model.keras')

    _, (test_images, test_labels) = mnist.load_data()

    correct = 0
    keras_correct = 0

    total = 0

    keras_predictions = keras_model.predict(test_images)

    for index, (image, label) in enumerate(zip(test_images, test_labels)):
        start = time.time_ns()
        prediction = np.argmax(model.get_output(image))
        end = time.time_ns()

        total += (end - start)

        if label == prediction:
            correct += 1

        if label == np.argmax(keras_predictions[index]):
            keras_correct += 1


    print(f'model accuracy: {correct / len(test_labels)}')
    print('Total execution time:', total / 1e9, 's')
    print('Average execution time:', (total / len(test_labels)) / 1e3, 'us')
    print(f'keras accuracy: {keras_correct / len(test_labels)}')

main()
