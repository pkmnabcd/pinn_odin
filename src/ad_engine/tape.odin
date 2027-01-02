package ad_engine

import "base:runtime"

import "../nn"

/*
Test whether the given index is out of the bounds of the given tape
*/
tape_idx_oob :: proc(tape: [dynamic]Tape_Item, idx: int) -> (is_oob: bool) {
    is_oob = idx < 0 || idx >= len(tape)
    return
}

@(private="file")
init_layer_vector :: proc(tape: ^[dynamic]Tape_Item, nn_slice: []f64) -> (ok: bool, err: runtime.Allocator_Error) {
    input_layer := Layer_Vector{}
    input_layer.taylor_coefficients, err = make([][]f64, 3) // c1, c2, and c3
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }

    // First taylor coefficients are the same as the values in the neural network
    input_layer.taylor_coefficients[0] = nn_slice

    // Second and Third coefficients slices need to be made
    for i in 1..<3 {
        input_layer.taylor_coefficients[i], err = make([]f64, len(nn_slice))
        if err != runtime.Allocator_Error.None {
            ok = false
            return
        }
    }

    // Make adjoints slice
    input_layer.adjoints, err = make([]f64, len(nn_slice))
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }

    num: int
    num, err = append(tape, input_layer)
    if err != runtime.Allocator_Error.None || num != 1 {
        ok = false
        return
    }
    ok = true
    return
}

/*
Initialize the tape with the tape items (including allocating slices and things as needed) from Inputs -> Outputs (not includuing loss functions yet)
*/
tape_init_no_loss :: proc(tape: ^[dynamic]Tape_Item, net: nn.Neural_Net) -> (ok: bool, err: runtime.Allocator_Error) {
    if len(tape) != 0 {
        ok = false
        return
    }

    // Init Input Vector
    ok, err = init_layer_vector(tape, net.input_layer)
    if !ok {
        return
    }

    // Init Hidden Layer Vectors, Activation Layer Vectors, Bias Vectors, Weight Matrices,
    // and the operations in order

    ok = true
    return
}

/*
Free all the memory associated with the tape except for the stuff that
is a part of the nn.Neural_Network struct
*/
tape_destroy :: proc(tape: ^[dynamic]Tape_Item) -> (ok: bool, err: runtime.Allocator_Error) {
    // Iterate over the whole tape from start to end and free
    // the memory that was created in the tape_init procedures
    // while leaving memory that is taken from the Neural_Net
    // struct input untouched

    // Finally the memory taken by the tape itself
    err = delete(tape^)
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }
    ok = true
    return
}
