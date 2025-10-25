# try an ANN model
import pickle
import time
from typing import cast
from tensorflow.keras.datasets import mnist
import numpy as np

from main import ANN
from model_name import model_name


def main():
    with open(model_name, "rb") as f:
        model = pickle.load(f)

    if type(model) != ANN:
        print("Model must be ANN")
        return

    model = cast(ANN, model)

    _, (test_images, test_labels) = mnist.load_data()
    test_dataset = test_images / 255
    test_dataset = test_dataset.reshape(test_dataset.shape[0], -1)

    correct = 0
    total = 0

    for image, label in zip(test_dataset, test_labels):
        start = time.time_ns()
        prediction = np.argmax(model.get_output(image))
        end = time.time_ns()
        total += (end - start)
        if label == prediction:
            correct += 1

    print(f'model accuracy: {correct / len(test_labels)}')
    print('Total execution time:', total / 1e9)
    print('Average execution time:', (total / len(test_labels)) / 1e3)

main()
