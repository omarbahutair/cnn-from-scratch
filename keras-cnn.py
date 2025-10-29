import tensorflow as tf
from keras import Sequential
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.python.keras.saving.saved_model.serialized_attributes import metrics

model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))

# model.add(Conv2D(64, (3, 3), activation='relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dense(10, activation='softmax'))

model.summary()

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

(X_train, y_train), (X_test, y_test) = mnist.load_data()

set_size = 30_000

train_dataset = X_train[:set_size]
y_dataset = y_train[:set_size]

model.fit(train_dataset, y_dataset, epochs=10, batch_size=64, validation_split=0.1)

print('Model accuracy: ')
model.evaluate(X_test, y_test)

model.save(filepath='mnist_keras_model.keras')
