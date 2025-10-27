# ANN from scratch implementation
## Introduction
In this project I built an ANN model from scratch as a part of larger project 
called applied-math where I started learning different machine learning models
and implementing them from scratch.

## Structure of ANNs
Before I start with explaining how ANNs work, it is crucial to explain their 
structure first. An ANN consists of multiple interconnected **layers**. Those
layers consist of multiple neurons, each neuron has an activation value **a**, 
we will get to how the activations are used in the feedforward part. Each 
neuron in layer (L) is connected through an edge ,each edge has a weight and we
will get to it's purpose in the feedforward part, to each neuron in 
layer (L + 1), causing the network to have this interweaving architecture. 
Below is an image of ANN architecture:

![ANN structure](https://media.geeksforgeeks.org/wp-content/cdn-uploads/20230602113310/Neural-Networks-Architecture.png)

Now albeit thinking about ANNs in this manner might make it easy to think of 
how data flows within it, when translating it into actual computations each 
layer is represented as a vector **a<sup>L</sup>**, where L is the layer index, 
and each value in that vector represents the activation of the corresponding 
neuron. And the weights that connect each layer are represented as weights 
matrix **W<sup>L</sup>**, where weight **W<sup>L</sup><sub>ij</sub>** 
represents the weight that connect **a<sup>L</sup><sub>j</sub>** to 
**a<sup>L + 1</sup><sub>i</sub>**.

## Feedforward
In an ANN you can go in two directions, forwards or backwards. the forwards 
direction is called feedforward. The goal of feedforward is to find the 
output for a given input. For instance, say you have an ANN with 3 layers, the
layers has 784, 32, and 10 neurons respectively. This ANN is supposed to take 
in a 28 by 28 image and spit out which digit does it think is in the image, how
would that go? Well, firstly you'd convert the image matrix into a 
784-dimensional vector and pass it as the activations of the input layer. Now 
to find the activation of the next layer, move forward, you will perform matrix
multiplication between the weights matrix of the first layer with the input 
layer, a general formula to find the activations of the next layer is: 
**a<sup>L+1</sup> = W<sup>L</sup> * a<sup>L</sup> + b<sup>L</sup>**. And 
you keep doing this until you reach the output layer. You can see this in the
following code snippet found in the predict method:
```python
activations[i + 1] = (weights @ activation.reshape(-1, 1) + biases.reshape(-1, 1)).flatten()
activations_before_relu[i + 1] = (weights @ activation.reshape(-1, 1) + biases.reshape(-1, 1)).flatten()
```

So far, the system works, well kinda, but it has a major problem. If you think 
about what we have been doing here, applying multiple linear transformations 
on a vector until we reach the end, we can instead collapse all the layers into
just two, and still get the same exact results. In other words, the problem 
with the current architecture is in its linearity which disallows it from 
learning complex features in the dataset. What we can do is introduce 
non-linearity by applying what is called activation functions to the inner and
output layers before passing them to the next. An activation function is a 
non-linear function that we apply on each neuron to introduce non-linearity to 
the network. There are different activation functions, for the inner layers the
most common one is ReLU(x) which returns 0 if x <= 0 and x if x > 0. For the 
output however we use different activation functions, two common ones are 
sigmoid and softmax. The formula of sigmoid function is 
**s(x) = 1 / (1+e<sup>-x</sup>)**, it is used to map any value of x into a 
value between 0 and 1 and is commonly used as an activation function for the 
output layer when the output is binary, one neuron. Softmax on the other hand, 
has a formula that looks like: 
**s(z<sub>i</sub>) = e<sup>z<sub>i</sub></sup> / (&Sigma;<sub>j</sub> e<sup>z<sub>j</sub></sup>)**. 
The softmax function is used to transform the layer into a list of 
probabilities and the output with the highest probability is the networks 
prediction of what the right output should be. The following shows the
implementation of activation functions and how they are applied on the layers:
```python
def relu(self, activations: np.ndarray) -> np.ndarray:
    return np.maximum(0, activations)

def sigmoid(self, activations: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-activations))

def softmax(self, activations: np.ndarray) -> np.ndarray:
    return np.exp(activations - np.max(activations)) / np.sum(np.exp(activations - np.max(activations)))
```
```python
if i + 1 != len(self.layers_dimensions) - 1:
    activations[i + 1] = self.relu(activations[i + 1])
elif self.output_activation_function_type == 'sigmoid':
    activations[i + 1] = self.sigmoid(activations[i + 1])
elif self.output_activation_function_type == 'softmax':
    activations[i + 1] = self.softmax(activations[i + 1])           
```

## Backpropagation
Now that we have learnt how to go forward in a network, we need to learn how to
go backwards. The backwards direction of the ANN is meant to train the data. 
The foundational idea of training any ML model is through gradient descent, in
which you define a loss function and using the gradient try to find the closest
local minima to minimize the error. The way it works in ANN is first you would 
fine the gradient of loss wrt each output. after that you would propagate the 
gradient using the chain rule of derivatives which will help you find the 
gradient of the loss wrt each weight in the ANN. After you find the gradients 
you subtract them from the weight. However, before doing that you need to 
multiply the gradient with a learning rate, learning rate is a heuristic 
variable that determines how big of a step you want to take towards the local 
minima. the reason you might want it to be smaller is because you could 
accidentally go past the local minima. However, you would also want to take big
enough steps to be able to get to the local minima fast enough. There are ways 
to optimize the learning rate, the most common one is adam's optimizer. 
However, in this from scratch implementation we set the learning rate to a 
constant value for the sake of simplicity. In the code backpropagation is
implemented with two primary functions, fit, and fit sample. the fit_sample is
responsible for fitting the model onto a single sample. Whilst the fit method
is responsible for passing each sample in the dataset to the fit_sample method
and doing it from the number of epochs passed. The following is the 
implementation of the fit and fit_sample:
```python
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

            for data, t in zip(dataset, target):
                self.fit_sample(data, t)
```
```python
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
```

## Results
After building the model I have tried it with two different datasets. The first
one was the XOR dataset and it was able to learn the dataset extremely well.
However, at times it would spit out average predictions, but when changing 
the number of neurons in the middle layers from 5 to 3 it worked much better.
After testing the model with XOR dataset I tried it on mnist dataset of numbers.
The structure was 786-64-32-10. The network was able to perform very well with
accuracy of 93.1% comparable to the one provided by keras (albeit slower training
times) which was able to achieve a 94% accuracy.