# Purpose
Determine the different loss functions (or categories of loss functions) that will be used in the PINN system.
I also want to discuss the implementation of the values and derivatives that are plugged into and outputted from the loss functions.
I have already discussed at length the structure of the neural network itself and how the NN-related derivatives get processed in the `plans/neural_network_and_automatic_differentiation.md` document, but since PINNs use different loss functions that vary even depending on the system of interest, it warrants further discussion here.

# PINN Loss Functions
Here, I will explain the different loss functions, their purposes, and when they may apply.
I will also calculate their derivatives with respect to the output variables $y$ so that those can be used in the backpropagation.
My main source for this is [this paper](https://www.sciencedirect.com/science/article/abs/pii/S0021999118307125).
I will support the use of datasets that use one, several, or all the error functions.

## Loss Functions
There are many loss functions that may be summed into the total loss function for some data point $i$.
For some data point $i$ in a dataset denoted with a subscript $s$, time values $t_s^i$, space values $\mathbf{x}_s^i$, a solution output value $y_s^i$, and a neural network output value $y(t,\mathbf{x})$, the following are the currently supported loss functions.
* $E_0$: Initial Conditions ($s=0$)
    * $`E_0=(y(0,\mathbf{x}_0^i)-y_0^i)^2`$
    * where $y_0^i$ is the initial value defined by some function of space.
* $E_p$: Periodic Boundary Conditions ($s=p$)
    * $`E_p=(y(t_p^i,\mathbf{x}_{p_1}^i)-y(t_p^i,\mathbf{x}_{p_2}^i))^2`$
    * where for all time there is some boundary condition $y(t,\mathbf{x}_1)=y(t,\mathbf{x}_2)$
* $E_b$: Function Boundary Conditions ($s=b$)
    * $`E_b=(y(t_b^i,\mathbf{x}_b^i)-y_b^i)^2`$
    * where $y_b^i$ is a boundary value defined by some function of space and time.
* $E_e$: Equation Satisfying ($s=e$)
    * $`E_e=(f(t_e^i,\mathbf{x}_e^i))^2`$
    * where $f(t,\mathbf{x})$ is the residual, or just the differential equation all set to one side with the other side of the equation being zero
* $E_d$: Data Value Coincidence ($s=d$)
    * $`E_d=(y(t_d^i,\mathbf{x}_d^i)-y_d^i)^2`$
    * where $y_d^i$ is a measured (not calculated by the neural network) value of $y(t_d^i,\mathbf{x}_d^i)$

## Combining Loss Functions
Each data point could use a different set of the loss functions.
For example, initial values could use $E_0$ while normal values might use $E_d$ and $E_e$.
When there are multiple loss functions, the total loss is added together with weight values decided by the user.
So the actual loss function is the following.

$$\mathcal{L}=\sum_sw_sE_s$$

## Derivatives
The automatic differentiation is seeded with the following derivative of the loss function with respect to itself.

$$\bar{\mathcal{L}}=\frac{\partial\mathcal{L}}{\partial\mathcal{L}}=1.0$$

Since the total loss function is composed of possibly several sub-loss functions, in order to get the derivative of the total loss with respect to the output variables, the adjoints of the sub-loss functions are required.
By the definitions explained in `plans/neural_network_and_automatic_differentiation.md`, the adjoint of each sub-loss function is the following.

$$\bar{E}_s=\bar{\mathcal{L}}\frac{\partial\mathcal{L}}{\partial E_s}=\bar{\mathcal{L}}w_s$$

For use in the gradient-descent algorithm, we must calculate for each output variable in the equation the derivative of the loss function with respect to that output variable.
Since the output variables $\mathbf{y}$ input into the sub-loss functions, this implies that the sub-loss functions are the descendents of $\mathcal{y}$ in the computational graph.
Thus, $\mathbf{y}$'s adjoint is the following.

$$\bar{\mathbf{y}}=\sum_s\bar{E}_s\frac{\partial E_s}{\partial\mathbf{y}}$$

Some sub-loss functions depend on just one output variable, while some depend on others.
So, we will have to account for that and treat all the cases.

### Single-Variable Loss Functions
#### Initial Value
The following is the derivative at $t=0$ at initial data point $\mathbf{x}_0^i$ of the initial condition error $E_0$ with respect to the associated output variable $y_0$ is the following.

$$\frac{\partial{E_0}}{\partial y_0}=2(y(0,\mathbf{x}_0^i)-y_0^i)$$

For the other output variables $y_j$ not associated with the initial value, the derivative is the following.

$$\frac{\partial{E_0}}{\partial y_j}=0$$

#### Function Boundary Conditions
The following is the derivative at $t_b^i$ at boundary data point $\mathbf{x}_b^i$ of the boundary condition error $E_b$ with respect to the associated output variable $y_b$ is the following.

$$\frac{\partial{E_b}}{\partial y_b}=2(y(t_b^i,\mathbf{x}_b^i)-y_b^i)$$

For the other output variables $y_j$ not associated with the boundary value, the derivative is the following.

$$\frac{\partial{E_b}}{\partial y_j}=0$$

#### Periodic Boundary Conditions
Periodic boundary conditions involve checking two different points ($y(t_p^i,\mathbf{x}_1^i$ and $y(t_p^i,\mathbf{x}_2^i$) against one another, so an extra forward pass is needed to get the outputs $\mathbf{y}$ for both points.
Once both sets of outputs are calculated, the loss functions can be calculated, and the backpropagation adjoints can be calculated with the following.
Defining $y_1=y(t_p^i,\mathbf{x}_1^i)$ and $y_2=y(t_p^i,\mathbf{x}_2^i)$, we get the following derivative for $y_1$.

$$\frac{\partial{E_p}}{\partial y_1}=2(y_1-y_2)$$

and for $y_2$ we get the following.

$$\frac{\partial{E_p}}{\partial y_2}=-2(y_1-y_2)$$

See the last section of this doc for a discussion of how these are actually used.

For the other output variables $y_j$ not associated with the boundary value, the derivative is the following.

$$\frac{\partial{E_p}}{\partial y_j}=0$$

#### Equation Satisfying
For a differential equation residual $f(t,\mathbf{x})$, getting the associated residual error's derivative requires knowing the derivative of $f$ with respect to each output $y$.
So, for each output variable $y$, the derivative is the following.

$$\frac{\partial{E_e}}{\partial y}=2\frac{\partial f}{\partial y}$$

This is probably different for each output variable, so the calculation must be provided by the user (or implemented automatically in the AD implementation).

#### Data Value Coincidence
For each output variable $y$, the derivative is the following.

$$\frac{\partial E_d}{\partial y}=2(y(t_d^i,\mathbf{x}_d^i)-y_d^i)$$

# Input, Output, and Processing Implementation Details
Here, I will explain how these systems will be implemented.
For each input, you will specify which kind of input it is, specifying which loss functions are relevant.
The weights for each loss function must also be specified.
Most loss functions are pretty simple, but many require a system where the relevant output is specified.
In the case of periodic boundary conditions, the loss function involves two different input points, so that case must also be handled.
So, the calculation of the loss functions, the various options and parameters that must be passed, and the process of backpropagation must handle these different cases.

Procedures will be defined for each loss function that will do the different calculations, pass in the inputs and indexes, and push the correct values onto the calculation tape.
For some (eg the periodic boundary conditions), caches will be made and passed in to store the inputs, outputs, and intermediate values so that the backward propagation can be done based on both inputs.
For example, with the periodic boundary conditions, after forward propagation is done with one set of inputs, all of the inputs, outputs, and intermediate values ($z$ and $h$ values) are saved in a cache while the second input has forward propagation done.
Once the loss function is calculated, backpropagation is done on the second set of inputs, and then the saved results from the first inputs are restored, and backpropagation is done with the first set.
This will add the total gradients from both inputs together.
