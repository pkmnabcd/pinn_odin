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
For some dataset denoted with a subscript $s$, time values $t_s^i$, space values $\mathbf{x}_s^i$, solution values $h_s^i$, and a neural network output value $h(t,\mathbf{x})$, the following are the currently supported mean-squared-error loss functions.
* $MSE_0$: Initial Conditions ($s=0$)
    * $`MSE_0=\frac{1}{N_0}\sum_{i=1}^{N_0}(h(0,\mathbf{x}_0^i)-h_0^i)^2`$
    * where there are $N_0$ values in your initial-data dataset, $h_0^i$ are the initial values defined by some function of space.
* $MSE_p$: Periodic Boundary Conditions ($s=p$)
    * $`MSE_p=\frac{1}{N_p}\sum_{i=1}^{N_p}(h(t_p^i,\mathbf{x}_{p_1}^i)-h(t_p^i,\mathbf{x}_{p_2}^i))^2`$
    * where there are $N_p$ values in your periodic boundary-condition dataset, and for all time there is some boundary condition $h(t,\mathbf{x}_1)=h(t,\mathbf{x}_2)$
* $MSE_b$: Function Boundary Conditions ($s=b$)
    * $`MSE_b=\frac{1}{N_b}\sum_{i=1}^{N_b}(h(t_b^i,\mathbf{x}_b^i)-h_b^i)^2`$
    * where there are $N_b$ values in your function boundary-condition dataset, $h_b^i$ are the boundary values defined by some function of space and time.
* $MSE_e$: Equation Satisfying ($s=e$)
    * $`MSE_e=\frac{1}{N_e}\sum_{i=1}^{N_e}(f(t_e^i,\mathbf{x}_e^i))^2`$
    * where there are $N_e$ values in this dataset, $f(t,\mathbf{x})$ is just the differential equation all set to one side with the other side of the equation being zero
* $MSE_d$: Data Value Coincidence ($s=d$)
    * $`MSE_d=\frac{1}{N_d}\sum_{i=1}^{N_d}(h(t_d^i,\mathbf{x}_d^i)-h_d^i)^2`$
    * where there are $N_d$ values in this dataset, $h_d^i$ is the measured (not calculated by the neural network) value of $h(t_d^i,\mathbf{x}_d^i)$

## Combining Loss Functions
Each data point could use a different set of the loss functions.
For example, initial values could use $MSE_0$ while normal values might use $MSE_d$ and $MSE_e$.
When there are multiple loss functions, the total loss is added together with weight values decided by the user.

## Derivatives
For use in the gradient-descent algorithm, we must calculate for each output variable in the equation the derivative of the loss function with respect to that output variable.
This implies the following loss function derivatives.

$$\frac{\partial\mathcal{L}}{\partial y_i}=\sum_s\frac{\partial MSE_s}{\partial y_i}$$

Some loss functions depend on just one output variable, while some depend on others.
So, we will have to account for that and treat all the cases.

### Single-Variable Loss Functions

# Input, Output, and Processing Implementation Details
Here, I will explain how these systems will be implemented.
