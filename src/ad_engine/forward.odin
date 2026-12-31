package ad_engine

// NOTE: put all the different versions of forward() here
// So like forward for linear layers, activation layers, loss, etc

// NOTE: I think I will initialize the tape with every operation from input -> output
// and then later have a function to also add the loss function stuff to the tape.
// I will pass the index of the .._Op to these different forward_... functions

forward_linear :: proc(tape: [dynamic]Tape_Item, idx: int) -> (ok: bool) {
    ok = true
    return
}
