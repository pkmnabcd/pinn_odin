# Purpose
Figure out how I will store and use the neural network.
This will involve figuring out how to store the needed values planning out how everyting will be calculated in an efficient manner (on CPU, just one thread for now since multithreading should be easy to add later).
First, I will plan the structure of the neural network, then I will plan how operations will happen, and how gradients will be calculated (for the purposes of gradient descent and calculating derivatives needed for the physics-informed part).

# Neural Network Structure
## Defining Layers
I plan to have my neural network structured in the following way:
First, I have the following neural network layers.
* An input layer $\mathbf{x}$ that is a column vector
* Hidden layers $\mathbf{z}_i$ in column vectors
* Hidden layers $\mathbf{h}_i$ in column vectors
* An output layer $\mathbf{y}$ that is a column vector
* A loss function $\mathcal{L}$ that returns a scalar loss

I also need the following weights and biases that are trained during gradient descent
* Bias column vectors $\mathbf{b}_i$
* Weight matrices $\mathbf{W}_i$

The index $i$ refers to the hidden layer number.
I hope to allow any number of layers, but if there are $n$ layers, then $i\in[1,2,\dots,n]$.
These layers trained parameters are mathematically related as follows.
Assume that there are $n$ hidden layers in the neural network.
* $\mathbf{z}_1=\mathbf{W}_1\mathbf{x}+\mathbf{b}_1$ the inputs feed into the first hidden layer.
* $\mathbf{h}_i=\tanh(\mathbf{z}_i)$, applied component-wise. I'm using the scalar-scalar activation function $\sigma(z)=\tanh(z)$.
* $`\mathbf{z}_i=\mathbf{W}_i\mathbf{h}_{i-1}+\mathbf{b}_i`$ (for $1<i<n$)
* $`\mathbf{y}=\mathbf{W}_n\mathbf{h}_{n-1}+\mathbf{b}_n`$ the last hidden layer activation feeds into the outputs.
* $\mathcal{L}(\mathbf{y})$ has not been defined yet since it is more complicated for PINNs.

## Representations
I will have struct that contains all the values in all the layers and trained parameters.
All of the column vectors are simply Odin slices, but the weight matrices are a bit more difficult.
Unfortunately, I can't use the Odin built-in `matrix` type because it can only contain a maximum of 64 values.
So, I have to implement a matrix myself.
They will be row-major slices of contiguous memory, meaning every value in a row of the matrix will be next to its row neighbors in memory, and the slice contains the entire matrix.

# Automatic Differentiation
So far, the hardest thing about doing this project seems to be calculating the derivatives needed for the loss function and gradient descent.
The derivatives in the loss function are the derivatives that are in the physics differential equation of interest.
The derivatives in gradient descent are $\frac{\partial\mathcal{L}}{\partial w_i}$ and $\frac{\partial\mathcal{L}}{\partial b_i}$ where $w_i$ is each individual weight in the NN and $b_i$ is each individual bias value in the NN.
These are essentially the effect that each weight and bias value has on the loss function, and optimizing the NN involves adjusting the weight and bias values to minimize $\mathcal{L}$.
These two classes of derivatives require two different methods to calculate.

## Physics Derivatives: METHOD

## Gradient Descent Derivatives: Reverse-Mode Automatic Differentiation
