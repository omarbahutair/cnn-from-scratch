# CNN implementation
import time
import numpy as np
from scipy.signal import convolve2d, correlate2d
from tensorflow.keras.datasets import mnist
import pickle

from ann import ANN
from util import one_hot
from model_names import mnist_cnn_model, mnist_cnn_model_convolve


class CNN:
    def __init__(self):
        # the CNN would take in a 28 * 28
        # the CNN would have 3 filters
        # the pooling size is 2 * 2
        self.image_dimensions = (28, 28)
        number_of_filters = 1
        self.filters_size = (3, 3)
        self.pool_size = 2
        self.ann_layers_dimensions = np.array([169, 32, 10])

        self.ann = ANN(
            layers_dimensions=self.ann_layers_dimensions,
            output_activation_function_type='softmax',
            cost_function_type='cce'
        )
        self.filters = np.array([np.random.rand(self.filters_size[0], self.filters_size[1]) for _ in range(number_of_filters)])

    def pool_image(self, image):
        n_rows, n_columns = image.shape
        reshaped_image = np.copy(image)

        extra_cols = n_columns % self.pool_size
        extra_rows = n_rows % self.pool_size

        if extra_cols != 0:
            reshaped_image = np.delete(reshaped_image, range(reshaped_image.shape[1] - extra_cols, reshaped_image.shape[1]), axis=1)

        if extra_rows != 0:
            reshaped_image = np.delete(reshaped_image, range(reshaped_image.shape[0] - extra_rows, reshaped_image.shape[0]), axis=0)

        H, W = reshaped_image.shape

        return reshaped_image.reshape(H // self.pool_size, self.pool_size, W // self.pool_size, self.pool_size).max(axis=(1, 3))

    def relu(self, matrix: np.ndarray):
        return np.maximum(matrix, 0)

    def process_filter(self, image: np.ndarray, filter: np.ndarray):
        assert self.filters_size == filter.shape, f'Invalid filter size {filter.shape} != {self.filters.size}'

        convolved_image = self.relu(convolve2d(image, filter, mode='valid'))

        return convolved_image

    def predict(self, input_data: np.ndarray):
        assert input_data.shape == self.image_dimensions, f'Image must be of shape {self.image_dimensions}'

        image = self.process_input(input_data)

        processed_image = image

        for filter in self.filters:
            processed_image = self.process_filter(processed_image, filter)
            processed_image = self.pool_image(processed_image)

        return self.ann.predict(processed_image.flatten())

    def process_image_for_learning(self, image: np.ndarray):
        processed_image = image
        filtered_images = []
        pooled_images = []

        for filter in self.filters:
            processed_image = self.process_filter(processed_image, filter)
            filtered_images.append(processed_image)
            processed_image = self.pool_image(processed_image)
            pooled_images.append(processed_image)

        return processed_image, filtered_images, pooled_images

    def unpool(self, original_matrix, pooled_matrix, gradient):
        repeated_pooled_matrix = np.repeat(np.repeat(pooled_matrix, 2, axis=0), 2, axis=1)
        repeated_gradient_matrix = np.repeat(np.repeat(gradient, 2, axis=0), 2, axis=1)

        missing_rows, missing_cols = np.array(original_matrix.shape) - np.array(repeated_pooled_matrix.shape)

        repeated_pooled_matrix = np.pad(repeated_pooled_matrix, ((0, missing_rows), (0, missing_cols)), mode='constant')
        repeated_gradient_matrix = np.pad(repeated_gradient_matrix, ((0, missing_rows), (0, missing_cols)), mode='constant')

        filtered_matrix = (original_matrix == repeated_pooled_matrix).astype(int)

        return filtered_matrix * repeated_gradient_matrix

    def process_input(self, input_data: np.ndarray):
        assert input_data.shape == self.image_dimensions, f'Image must be of shape {self.image_dimensions}'

        return input_data / 255

    def get_output(self, input_data: np.ndarray):
        return self.predict(input_data)[0][-1]

    def fit_sample(self, input_data: np.ndarray, target: np.ndarray):
        assert input_data.shape == self.image_dimensions, f'Image must be of shape {self.image_dimensions}'

        image = self.process_input(input_data)

        processed_image, filtered_images, pooled_images = self.process_image_for_learning(image)
        pooled_images.insert(0, image)
        pooled_images = pooled_images[::-1]
        neurons_gradients, i, j = self.ann.fit_sample(processed_image.flatten(), target)

        processed_images_gradients = [neurons_gradients[-1].reshape(processed_image.shape)]
        filters_gradients = []

        for i, (filter, img) in enumerate(zip(self.filters[::-1], filtered_images[::-1])):
            pooled_image = pooled_images[i]
            unpooled_image_gradient = self.unpool(img, pooled_image, processed_images_gradients[i])

            processed_images_gradients.append(correlate2d(unpooled_image_gradient, filter, mode='full'))
            filters_gradients.append(np.flip(correlate2d(pooled_images[i + 1], unpooled_image_gradient, mode='valid')))

        learning_rate = 0.01

        self.filters = [a - b * learning_rate for a, b in zip(self.filters, filters_gradients[::-1])]

    def get_average_error(self, sample_set, sample_target):
        output = np.array([np.array(self.predict(input_data)[0][-1]) for input_data in sample_set])
        error = -1 / len(output) * np.sum(sample_target * np.log(np.clip(output, 1e-5, None)))

        return error


    def fit(self, images: np.ndarray, targets: np.ndarray, sample_data: np.ndarray, sample_label: np.ndarray, epochs = 10):
        assert images.shape[1:] == self.image_dimensions, f'dataset must have (N, {self.image_dimensions}) dimensions'
        assert (targets.shape[1] ==
                self.ann_layers_dimensions[-1]), f'target must have (N, {self.ann_layers_dimensions[-1]}) dimensions'

        for epoch in range(epochs):
            print('Epoch', epoch, self.get_average_error(sample_data, sample_label))

            for data, t in zip(images, targets):
                self.fit_sample(data, t)



def main():
    set_size = 30000

    (dataset_input, dataset_output), (test_dataset, test_labels) = mnist.load_data()

    dataset = dataset_input[:set_size]
    output = dataset_output[:set_size]

    output = one_hot(output)

    mnist_cnn = CNN()

    test_sample_idx = 12
    initial_output = mnist_cnn.get_output(test_dataset[test_sample_idx])
    print('Initial model trial:')
    print('Ideal output: ', test_labels[test_sample_idx])
    print('Predictions: ', initial_output)
    print('Highest probability: ', np.argmax(initial_output))

    start = time.time_ns()
    mnist_cnn.fit(dataset, output, test_dataset[:1000], one_hot(test_labels[:1000]), epochs=7)
    end = time.time_ns()

    print(f'Training time: {(end - start) / 1e6} ms')

    final_output = mnist_cnn.get_output(test_dataset[test_sample_idx])
    print('Final model trial:')
    print('Ideal output: ', test_labels[test_sample_idx])
    print('Predictions: ', final_output)
    print('Highest probability: ', np.argmax(final_output))

    with open(mnist_cnn_model_convolve, "wb") as f:
        pickle.dump(mnist_cnn, f)

# main()
