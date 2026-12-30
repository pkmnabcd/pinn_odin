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
* $`\mathbf{z}_i=\mathbf{W}_i\mathbf{h}_{i-1}+\mathbf{b}_i`$ (for $i>1$)
* $`\mathbf{y}=\mathbf{W}_{n+1}\mathbf{h}_n+\mathbf{b}_{n+1}`$ the last hidden layer activation feeds into the outputs.
* $\mathcal{L}(\mathbf{y})$ has not been defined yet since it is more complicated for PINNs.

## Representations
I will have struct that contains all the values in all the layers and trained parameters.
All of the column vectors are simply Odin slices, but the weight matrices are a bit more difficult.
Unfortunately, I can't use the Odin built-in `matrix` type because it can only contain a maximum of 64 values.
So, I have to implement a matrix myself.
They will be row-major slices of contiguous memory, meaning every value in a row of the matrix will be next to its row neighbors in memory, and the slice contains the entire matrix.

## Initializaing
The neural network's weights and biases have to be initialzed.
We will initialize all bias values with zero.
For the weight values, we will use [Glorot/Xavier Initialization](https://en.wikipedia.org/wiki/Weight_initialization).
We will uniformly sample the weight values for layer $\ell$ within the following range:

```math
\left(-\sqrt{\frac{6}{n_{\ell-1}+n_{\ell+1}}},\sqrt{\frac{6}{n_{\ell-1}+n_{\ell+1}}}\right)
```

where $n_{\ell-1}$ is the number of inputs into the layer and $n_{\ell+1}$ is the number of outputs out of the layer.

# Automatic Differentiation
So far, the hardest thing about doing this project seems to be calculating the derivatives needed for the loss function and gradient descent.
The derivatives in the loss function are the derivatives that are in the physics differential equation of interest.
The derivatives in gradient descent are $\frac{\partial\mathcal{L}}{\partial w_i}$ and $\frac{\partial\mathcal{L}}{\partial b_i}$ where $w_i$ is each individual weight in the NN and $b_i$ is each individual bias value in the NN.
These are essentially the effect that each weight and bias value has on the loss function, and optimizing the NN involves adjusting the weight and bias values to minimize $\mathcal{L}$.
These two classes of derivatives require two different methods to calculate.

## Physics Derivatives: Forward-Mode Automatic Differentiation with Truncated Taylor Jets
For the loss functions in PINNs, we need the derivative of the outputs $y$ with respect to the inputs $x$.
We can use forward-mode automatic differentiation to calculate these $dy/dx$ derivatives for $n$ inputs in $n$ forward passes.
In physics, we often need both first and second-order derivatives, so we can't just use the normal forward-pass differentiation.
We will make use of truncated taylor jets in order to get higher-order derivatives.
Most of my information comes from the [Jet Wikipedia Page](https://en.wikipedia.org/wiki/Jet_(mathematics)).

### Jets
#### Definition
In math, a jet is an operation that takes a differentiable function $f$ and produces an abstract polynomial, the Taylor polynomial (truncated Taylor series) of $f$, at each point of its domain.
A $k$-jet of $f$ at $x_0$ is defined as the following polynomial.
```math
(J_{x_0}^kf)(\epsilon)=\sum_{i=0}^k\frac{f^{(i)}(x_0)}{i!}\epsilon^i
```
or
```math
(J_{x_0}^kf)(\epsilon)=f(x_0)+f'(x_0)\epsilon+\frac{f''(x_0)}{2!}\epsilon^2+\dots+\frac{f^{(k)}(x_0)}{k!}\epsilon^k
```

We can further simplify the representation by gathering the taylor polynomial coefficients.
```math
(J_{x_0}^kf)(\epsilon)=f_0+f_1\epsilon+f_2\epsilon^2+\dots+f_k\epsilon^k
```
where
```math
f_i=\frac{f^{(i)}(x_0)}{i!}
```

#### Composition
An important property of jets is that if two functions $f\colon\mathbb{R}^m\to\mathbb{R}^\ell$ and $g\colon\mathbb{R}^n\to\mathbb{R}^m$ are composed like $f\circ g\colon\mathbb{R}^n\to\mathbb{R}^\ell$, then their jets are composed with the following property because of the chain rule.

```math
J_{g(x_0)}^kf\circ J_{x_0}^kg=J_{x_0}^k(f\circ g)
```
So, if you find the composition of two jets, then that is the same as finding the jet of a composition.
These properties of jets are vital for efficiently finding our neural network's $dy/dx$ values at $x_0$.

### The Usage of Jets
A neural network involves a lot of compositions of functions that take the input and turn it into the output.
Say that we have some intermediate results in the neural network.
This represents a composition of functions starting from the input variable $x=x_0$.
If we only want second-order derivatives, then we only keep $\epsilon$ terms up to $\epsilon^2$ ($k=2$).
Call the jet $c=c_0+c_1\epsilon+c_2\epsilon^2$, where the coefficients $c_i$ are as defined above.
If you want to apply a function $f$ to $c_0=c(x_0)$, then use the composition property to get the composed jet centered around $c_0=c(x_0)$.
```math
(J_{c_0}^2f)(\delta)=f_0+f_1\delta+f_2\delta^2
```
where $\delta$ is the offset from $c_0$, and thus $\delta=c_1\epsilon+c_2\epsilon^2$, and similar to $c$ above, $f_i=\frac{1}{i!}f^{(i)}(c_0)$.
```math
(J_{x_0}^2(f\circ g))(\epsilon)=(J_{x_0}^2f)(\delta)\circ(J_{x_0}^2g)(\epsilon)
```
```math
\implies(J_{x_0}^2(f\circ g))(\epsilon)=f_0+f_1(c_1\epsilon+c_2\epsilon^2)+f_2(c_1\epsilon+c_2\epsilon^2)^2
```
Once you expand the polynomials and truncate $\epsilon^i$ terms for $i>2$, then you get the following result.
```math
\implies(J_{x_0}^2(f\circ g))(\epsilon)=f_0+f_1c_1\epsilon+(f_1c_2+f_2c_1^2)\epsilon^2
```
Recalling that
```math
f_i=\frac{1}{i!}f^{(i)}(c_0),
```
```math
\implies(J_{x_0}^2(f\circ g))(\epsilon)=f(c_0)+f'(c_0)c_1\epsilon+(f'(c_0)c_2+\frac{f''(c_0)}{2}c_1^2)\epsilon^2
```
This all yields the composition's coefficients:
* $(f\circ c)_0=f(c_0)$
* $(f\circ c)_1=f'(c_0)c_1$
* $`(f\circ c)_2=f'(c_0)c_2+\frac{1}{2}f''(c_0)c_1^2`$

This is how we will propagate the derivatives forward until we calculate $y$'s jet $J_{x_0}^2y)(\epsilon)$, at which point we will use the coefficients' relation to the derivatives (described above).

Now that we have that math finished, we must discuss how to apply this jet method to our use cases.

### The Jets of Our Functions
The two functions that are needed to go from $dx/dx$ to $dy/dx$ in the forward passes are a lienar function and the activation function.
We also will use vectorized inputs, linear layers, and activation layers.

#### Linear Layers
The linear layers have the form:
$$\mathbf{z}=\mathbf{W}\mathbf{a}+\mathbf{b}$$
$\mathbf{W}$ is the weights matrix that is optimized by gradient descent, and $\mathbf{b}$ is the bias vector that is also optimized by gradient descent.
$\mathbf{z}$ depends on the input $\mathbf{a}$, which can be the input variables or the previous activation function.
For a given variable $a\in\mathbf{a}$, there are saved the taylor coefficients $a_0$, $a_1$, and $a_2$.
For a given output $z\in\mathbf{z}$, there are saved the taylor coefficients $z_0$, $z_1$, and $z_2$.
Through the derivatives and coefficient definitions, these are related by the following.
* $`z_0=\sum_cW_{r,c}(a_c)_0+b_r`$
* $`z_1=\sum_cW_{r,c}(a_c)_1`$
* $`z_2=\sum_cW_{r,c}(a_c)_2`$

In the vectorized practice, this becomes
* $`\mathbf{z}_0=\mathbf{W}\mathbf{a}_0+\mathbf{b}`$
* $`\mathbf{z}_1=\mathbf{W}\mathbf{a}_1`$
* $`\mathbf{z}_2=\mathbf{W}\mathbf{a}_2`$

#### Activation Layers
The activation function we use is the $\tanh$ function.
This is applied element-wise to the input vector.
We know that this function has the following derivatives.
* $\tanh'(x)=1-\tanh^2(x)$
* $\tanh''(x)=-2\tanh(x)\tanh'(x)$

This yields the following Taylor jet coefficients when applied to the above derivation (given an input $\mathbf{z}$ and an output $\mathbf{h}$), where everything is done element-wise.
* $\mathbf{h}_0=\tanh(\mathbf{z}_0)$
* $\mathbf{h}_1=(1-\tanh^2(\mathbf{z}_0)\odot\mathbf{z}_1$
* $\mathbf{h}_2=(1-\tanh^2(\mathbf{z}_0))\odot\mathbf{z}_2-\tanh(\mathbf{z}_0)(1-\tanh^2(\mathbf{z}_0))\odot\mathbf{z}_1$

### Forward-Mode AD Jets Implementation
We will use the derived formulas for the Taylor jets and save the coefficients in the variables in the Tape discussed in the final section below.
For each dataset example, we will have to do a forward pass one time for each input variable.
So, if there are $n$ input variables, then we have to do $n$ forward passes to get all the $dy/dx$ data we need in order to calculate the loss function and do backpropagation.
We should be able to use the same NN repeatedly throughout the repeated forward passes as long as we save the $y$ Taylor coefficients (or calculate the derivatives) after each pass.
Each pass, we will initialize the input array's coefficients with the following data.
Assume there are $n$ inputs and we're doing input $i$'s forward pass.
* $\mathbf{x}_0=\mathbf{x}$ (initialize $x_0$ with the input value)
* $\mathbf{x}_1=\mathbf{i}$ (init with zeros except for input $i$'s which is 1.0)
* $\mathbf{x}_2=\mathbf{0}$ (init with all zeros)

Each forward pass, change which $x_1$ value is 1.0.

After each pass is finished ($y$ is calculated), we extract the derivatives for each $y$, and for just one $x$ by the following relation:
* $y=y_0$
* $\frac{dy}{dx}=y_1$
* $\frac{d^2y}{dx^2}=2y_2$

Once you do that for each input variable, you have the derivatives needed for the loss function.

## Gradient Descent Derivatives: Reverse-Mode Automatic Differentiation
For the gradient descent process, we need the derivatives of the loss function $\mathcal{L}$ with respect to each weight and bias parameter.
This can be obtained with one pass using the reverse-mode automatic differentiation (reverse-mode AD) method.
I'll go ahead and cite my sources now.
The following were super helpful when learning about this method.
For learning the concept and some implementation details: [Hugging face article](https://huggingface.co/blog/andmholm/what-is-automatic-differentiation) and [Rufflewind blog](https://rufflewind.com/2016-12-30/reverse-mode-automatic-differentiation).
For providing actual equations and succinctly explaining the specifics of the reverse method: [the Wikipedia article](https://en.wikipedia.org/wiki/Automatic_differentiation#Reverse_accumulation)
For applying the method to neural networks and the math of the vectorized version: [a tutorial by the U of Toronto CS department](https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://www.cs.toronto.edu/~rgrosse/courses/csc2541_2022/tutorials/tut01.pdf&ved=2ahUKEwij1_HPxNaYAxXmB4AAHZKADVMQFnoECCIQAQ&usg=AOvVaw1M0_EAWd70u7o_w1uSdjLc).

### Reverse-Mode AD Theory
To use reverse-mode AD, you have to keep track of the operations involved with the calculations starting from the input nodes to the loss function (the forward pass).
As you do the forward pass, you build a DAG graph of the 'elementary operations' that take place on the way.
'Elementary operations' are things like addition, subtraction, or the application of a function.
Essentially, these operations have a known derivative.
Until at least the calculation of the loss function, these operations are easy enough to calculate between each layer of the NN.
For each of these operations in the forward pass, in the backwards pass, we can use the information we track to easily get the partial derivatives we seek.
This comes from a result of the chain rule.

We define the quantities of interest as adjoints $\bar{w}_i$: derivatives of a chosen output variable $y$ with respect to a subexpression $w_i$.
We define this mathematically as the following.

$$\bar{w}_i=\frac{\partial y}{\partial w_i}$$

$w_i$ could be a weight, bias, hidden layer node, or any other node in our NN.
Recall that these adjoints are precicely what we need for gradient descent.
By the chain rule, if an intermediate result $w_i$ is used direcly in a later part of the forward pass (like $z_1$ feeding into $h_1$), then the following is also true.

```math
\bar{w}_i=\sum_{j\in\text{successors of }i}\bar{w}_j\frac{\partial w_j}{\partial w_i}
```

We can compute the adjoints starting from the seed adjoint $\bar{\mathcal{L}}=\frac{\partial\mathcal{L}}{\partial\mathcal{L}}=1$.
Because of the structure of the neural network, instead of calculating all the adjoints individually, we can batch them with the same structure as was discussed in the [NN Layers Section](#defining-layers).
Say we have $n$ hidden layers in our neural network.
The diagram below shows the structure of the computational graph, and demonstrates the successors of each layer and set of properties.

```mermaid
flowchart LR
  subgraph Inputs Vector
    x((x))
  end

  subgraph Hidden Layer 1
    z1((z1))
  end

  subgraph Activations 1
    h1((h1))
  end

  subgraph Hidden Layer 2
    z2((z2))
  end

  subgraph Other Hidden Layers and Activations
    dots([ ... ])
  end

  subgraph Hidden Layer n
    zn((zn))
  end

  subgraph Activations n
    hn((hn))
  end

  subgraph NN Outputs
    y((y))
  end

  subgraph Loss
    loss((loss))
  end

  subgraph True Outputs
    true((true))
  end

  subgraph Weights 1
    W1((W1))
  end

  subgraph Biases 1
    b1((b1))
  end

  subgraph Weights 2
    W2((W2))
  end

  subgraph Biases 2
    b2((b2))
  end

  subgraph Weights n
    Wn((Wn))
  end

  subgraph Biases n
    bn((bn))
  end

  subgraph Weights n+1
    Wn1((Wn+1))
  end

  subgraph Biases n+1
    bn1((bn+1))
  end

  x --> z1
  W1 --> z1
  b1 --> z1

  z1 --> h1

  h1 --> z2
  W2 --> z2
  b2 --> z2

  z2 -.-> dots

  dots -.-> zn
  Wn --> zn
  bn --> zn

  zn --> hn

  hn --> y
  Wn1 --> y
  bn1 --> y

  y --> loss
  true --> loss
```

Using the above formulas and the mathematical relationships defined in the [NN Layers Section](#defining-layers) and the diagram, we get the following adjoints (in approximately chronological order).
* $\bar{\mathcal{L}}=\frac{\partial\mathcal{L}}{\partial\mathcal{L}}=1$ (the seed adjoint)
* $\bar{\mathbf{y}}=\bar{\mathcal{L}}\frac{\partial\mathcal{L}}{\partial\mathbf{y}}$ (depends on the error function, which is somewhat complicated for PINNs)
* $`\bar{\mathbf{h}}_n=\mathbf{W}_{n+1}^T\bar{\mathbf{y}}`$
* $`\bar{\mathbf{W}}_{n+1}=\bar{\mathbf{y}}\mathbf{h}_n^T`$
* $`\bar{\mathbf{b}}_{n+1}=\bar{\mathbf{y}}`$
* $\bar{\mathbf{z}}_i=\bar{\mathbf{h}}_i\circ(1-\tanh^2(\mathbf{z}_i))$ where $\circ$ is component-wise multiplication, and $(1-\tanh^2(\mathbf{z}_i))$ is the derivative of our activation function.
* $`\bar{\mathbf{h}}_i=\mathbf{W}_{i+1}^T\bar{\mathbf{z}}_{i+1}`$ (for $i\neq n$)
* $`\bar{\mathbf{W}}_i=\bar{\mathbf{z}}_i\mathbf{h}_{i-1}^T`$ (for $i\neq1$ and $i<n+1$)
* $\bar{\mathbf{b}}_i=\bar{\mathbf{z}}_i$ (for $i<n+1$)
* $\bar{\mathbf{W}}_1=\bar{\mathbf{z}}_1\mathbf{x}^T$
* $\bar{\mathbf{x}}=\mathbf{W}_1^T\bar{\mathbf{z}}_1$

These are the adjoints that we need to optimize the neural network.
These will be computed in reverse-computation order.
Once we have the adjoints for all the weights and biases, we use that information to adjust them such that the loss will decrease.

### Reverse-Mode AD Implementation
I will implement the calculations of the forward pass and backpropagation by using a tape data structure inspired by the Wengert List.
This data structure is essentially a list of inputs, outputs, intermediate calculations, and the operations that happen in between.
The tape values be structs that involve tagged unions so that we can efficiently store different things for operations and values.
Values stored in the tape (like inputs, intermediate values, and outputs) store slices (pointer and length) of the vectorized values and adjoints.
Operations stored in the tape (like the linear combinations of inputs, weights, and biases) store the indexes in the tape of the inputs and outputs.
These can be unary, binary, ternary, etc operators, so it must store possibly several indices.
In the forward pass, you add these values and operations to the tape as you do the processing for the forward pass.
Once the forward pass completes, the backward pass involves setting the loss function's adjoint to 1.0 and then going backwards in the tape doing the adjoint calculations for the INPUT values in the forward pass (since they depend on the forward pass's OUTPUT's adjoint).
The different calculations for the forward and backwards passes will be handled just with switch statements in the functions that call them.
The adjoint values should be initialized to 0.0 for all but the loss function(s) and adjoints should add to that value so that the affects of multiple variables can be added.
