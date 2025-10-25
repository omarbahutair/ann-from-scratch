from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist

def main():
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    x_train = train_images.reshape((60000, 784)).astype("float32") / 255.0
    x_test = test_images.reshape((10000, 784)).astype("float32") / 255.0

    number_of_samples = 10000

    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    model.fit(x_train[:number_of_samples], train_labels[:number_of_samples], epochs=10, batch_size=64, validation_split=0.1)

    print('Modal accuracy: ')
    model.evaluate(x_test, test_labels)

main()