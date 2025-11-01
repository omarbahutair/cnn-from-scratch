# CNN from scratch (Convolutional Neural Networks)

## Introduction
In this project I built a CNN model from scratch as a part of larger project 
called applied-math where I started learning different machine learning models 
and implementing them from scratch.

## Purpose
ANN models are powerful in learning complex features in a dataset. However,
they are limited with dealing with images for two primary reasons:
1. They can become very computationally costly due to the large input sizes
   produced by images.
2. They fail to learn positional relations in images since each pixel will be
   treated separately.

CNNs where developed to remove those limitations.

## Structure
The structure of the CNN model can be boiled down to three main stages.
1. Convolution Layer: The convolution layer is responsible on focusing on 
   different features of the image.
2. Pooling Layer: The pooling layer is responsible to efficiently downsize the 
   image while maintaining the important details.
3. A feed forward (ANN) layer: It can map the downsized image with all the 
   important details into the desired output

## How it works in detail
### Convolution layer
In the convolution layer a kernel is convoluted over the image (or the output 
of the previous layer), This convolution helps the model focus on specific
features of the image. The kernel size may vary depending on the application
type, but usually we start of with 3 by 3. You could also apply different 
kernels and stack them before passing them to the pooling layer. The following
is the method responsible for the convolution layer in the prediction process:
```python
    def process_filter(self, image: np.ndarray, filter: np.ndarray):
        assert self.filters_size == filter.shape, f'Invalid filter size {filter.shape} != {self.filters.size}'

        convolved_image = self.relu(convolve2d(image, filter, mode='valid'))

        return convolved_image
```

### Pooling layer
The pooling layer is responsible for efficiently downsizing the image while
maintaining the important details. The general idea of pooling is to map an
array of pixels into a single pixel. This array of pixels are selected by
creating a window (usually size 2 by 2) and sliding it over the image. The
pixels inside the window are then mapped to a single pixel, There are two 
primary ways of mapping which are the following:
1. Max pooling: the way it works is you take in the pixels inside the window
   and return the pixel with the highest value.
2. Average pooling: you take in the values of the pixels inside the window and
   return their average value.

In the from-scratch implementation we only implemented max pooling and the
following is the implementation:
```python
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
```

### ANN layer
Finally, After the image has gone through multiple layers of convolution and 
max pooling The final output is passed on to an feed forward network that will
produce the final output. Details of the implementation has already been 
covered in the ann-from-scratch project.


## Backpropagation
The backpropagation process is fairly similar to the one in ANNs but there are
a few things I want to explain.

### Pooling gradient
Since we only implemented max pooling to get the gradient of the unpooled image
all we have to do is unpool the pooled image. The unpooling method is
implemented in the following code snippet:
```python
    def unpool(self, original_matrix, pooled_matrix, gradient):
        repeated_pooled_matrix = np.repeat(np.repeat(pooled_matrix, 2, axis=0), 2, axis=1)
        repeated_gradient_matrix = np.repeat(np.repeat(gradient, 2, axis=0), 2, axis=1)

        missing_rows, missing_cols = np.array(original_matrix.shape) - np.array(repeated_pooled_matrix.shape)

        repeated_pooled_matrix = np.pad(repeated_pooled_matrix, ((0, missing_rows), (0, missing_cols)), mode='constant')
        repeated_gradient_matrix = np.pad(repeated_gradient_matrix, ((0, missing_rows), (0, missing_cols)), mode='constant')

        filtered_matrix = (original_matrix == repeated_pooled_matrix).astype(int)

        return filtered_matrix * repeated_gradient_matrix
```

### Convolution Gradient
So, there are two things that we need to find the gradient of in the 
convolution layer, the kernel, and the unpooled image. For the image we can
convolve the kernel over the gradient matrix to get the gradient of the 
unpooled image. And for the kernel, we can first correlate the gradient over
the unpooled image and then flip the output matrix 180deg.

Another approach, we could change the way the prediction works by correlating
the kernel over the image instead of convolution, which will simplify 
backpropagation since we can find the gradient of the unpooled image by 
correlating the gradient over the gradient matrix. And we can find the gradient
of the kernel by convoluting the gradient matrix over the unpooled image. But
either methods would work.

In my original implementation I first implemented the latter approach (you can 
find it in earlier commits), but then changed it to the former for the sake of 
matching the idea of convolution in prediction instead of correlation.

The snippet responsible for finding the gradients are the following:
```python
            processed_images_gradients.append(correlate2d(unpooled_image_gradient, filter, mode='full'))
            filters_gradients.append(np.flip(correlate2d(pooled_images[i + 1], unpooled_image_gradient, mode='valid')))
```

## Results
After implementing my system from scratch I trained the model on the mnist 
dataset of numbers. The performance of the modal was around the same as the ANN
(94%), and I believe the reason is because of the lack of implementing multiple 
filters in parallel, since I was able to yield much better performance using 
the keras model (97%).