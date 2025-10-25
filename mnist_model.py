import time
from tensorflow.keras.datasets import mnist
import numpy as np
import pickle

from util import one_hot
from main import ANN
from model_name import model_name


def main():
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    starting_sample = 0
    number_of_samples = 10000
    dataset = train_images[starting_sample: number_of_samples + starting_sample] / 255
    dataset = dataset.reshape(dataset.shape[0], -1)
    dataset_labels = train_labels[starting_sample: number_of_samples + starting_sample]

    dataset_test = test_images[starting_sample: number_of_samples + starting_sample] / 255
    dataset_test = dataset_test.reshape(dataset_test.shape[0], -1)
    dataset_labels_test = test_labels[starting_sample: number_of_samples + starting_sample]

    dataset_labels = one_hot(dataset_labels)
    dataset_labels_test = one_hot(dataset_labels_test)

    model = ANN(np.array([784, 64, 32, 10]), 'softmax', 'cce')

    print(f"The error of the model before training: {model.get_average_error(dataset_test, dataset_labels_test)}")

    start = time.time_ns()
    model.fit(dataset, dataset_labels, sample_dataset=dataset_test, sample_target=dataset_labels_test, epochs=10)
    end = time.time_ns()

    print(f'Training time: {(end - start) / 1e6} ms')

    print(f"The error of the model after training: {model.get_average_error(dataset_test, dataset_labels_test)}")

    save_model = input("Save model? (y/n): ")

    if save_model == 'y':
        with open(model_name, "wb") as f:
            pickle.dump(model, f)

main()
