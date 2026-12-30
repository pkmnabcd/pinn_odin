# Purpose
Lay out the structure of my program so I know how I'm organizing everything.

# Packages
The main packages will be the following.
* `main`: the main running of the program
* `mat`: the row-major matrix type that I'll have to implement since the built-in matrix type can only contain 64 values.
* `vec`: a couple functions for common vector operations
* `pinn`: the creation, options setting, and running of the physics-informed neural network
* `ad_tape`: the forward and backward automatic differentiation tape structure and operations
    * Includes all the truncated taylor jets and adjoints and stuff
    * Also includes the various loss functions
    * It also includes saving copies of portions of the tape for use in other functions
* `data_io`: handles the reading and saving of input datasets and output predictions
* `nn_io`: handles the reading of NN parameters for running the program with a saved NN and the writing of NN parameters to data files for reuse.
