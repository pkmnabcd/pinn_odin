# Purpose
Lay out the structure of my program so I know how I'm organizing everything.

# Packages
The main packages will be the following.
* `main`: the main running of the program
* `mat`: the row-major matrix type that I'll have to implement since the built-in matrix type can only contain 64 values.
* `vec`: a couple functions for common vector operations
* `nn`: the structure, creation, and operations of the neural network itself
    * This package's `Neural_Net` struct controls the creation of data that is needed with and without training.
* `ad_engine`: the forward and backward automatic differentiation tape structure and operations
    * Includes all the truncated taylor jets and adjoints and stuff
    * Also includes the various loss functions
    * It also includes saving copies of portions of the tape for use in other functions
    * This package's structs and functions also contain buffers that are used while training the neural network.
        * For example, `nn` creates the slice for the layer values (needed when training and not), while `ad_engine` also creates the slices for the adjoints and other taylor coefficients.
* `pinn`: the options setting and running of the physics-informed neural network
* `data_io`: handles the reading and saving of input datasets and output predictions
* `nn_io`: handles the reading of NN parameters for running the program with a saved NN and the writing of NN parameters to data files for reuse.

## AD Engine
This package will depend on the `nn`, `vec`, and `mat` packages.
The packages `pinn` and maybe `main` will depend on it.

I will define the various structs I need for the package in `ad_engine/types.odin`.
These will be the tape item type, the types that union with it, and things like that.
The package will define relatively simple `forward` and `backward` functions that use switch statements to do call different versions that actually modify the tape and apply the derivatives and stuff.
I will have files like `ad_engine/forward.odin` and `ad_engine/backward.odin` to define these different alterations.

First, I will add things to the tape and set some settings based on input from `pinn`.
I will initialize input -> output to the tape, do the forward passes needed to get the derivatives, then add the correct sub-loss and loss functions to the tape.
In my forward and backward functions, I will pass the tape and index of the associated operation in the tape.
