# Purpose
Determine the different loss functions (or categories of loss functions) that will be used in the PINN system.
I also want to discuss the implementation of the values and derivatives that are plugged into and outputted from the loss functions.
I have already discussed at length the structure of the neural network itself and how the NN-related derivatives get processed in the `plans/neural_network_and_automatic_differentiation.md` document, but since PINNs use different loss functions that vary even depending on the system of interest, it warrants further discussion here.

# PINN Loss Functions
Here, I will explain the different loss functions, their purposes, and when they may apply.
I will also calculate their derivatives with respect to the output variables $y$ so that those can be used in the backpropagation.
My main source for this is [this paper](https://www.sciencedirect.com/science/article/abs/pii/S0021999118307125).

# Input, Output, and Processing Implementation Details
Here, I will explain how these systems will be implemented.
