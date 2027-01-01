package ad_engine

// NOTE: put all the different versions of forward() here
// So like forward for linear layers, activation layers, loss, etc

// NOTE: I think I will initialize the tape with every operation from input -> output
// and then later have a function to also add the loss function stuff to the tape.
// I will pass the index of the .._Op to these different forward_... functions

forward_linear :: proc(tape: [dynamic]Tape_Item, op_idx: int) -> (ok: bool) {
    // Make sure op_idx is valid and tape item is correct type
    if tape_idx_oob(tape, op_idx) {
        ok = false
        return
    }
    lin_op_item := tape[op_idx].(Linear_Op) or_return

    // TODO: Maybe move all the validation to another function

    // Make sure op struct's indexes are valid
    if tape_idx_oob(tape, lin_op_item.input_idx) || tape_idx_oob(tape, lin_op_item.weights_idx) || tape_idx_oob(tape, lin_op_item.bias_idx) || tape_idx_oob(tape, lin_op_item.out_idx) {
        ok = false
        return
    }

    // Make sure all needed tape items are completely initialized

    ok = true
    return
}
