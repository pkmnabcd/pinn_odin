package ad_engine

/*
Test whether the given index is out of the bounds of the given tape
*/
tape_idx_oob :: proc(tape: [dynamic]Tape_Item, idx: int) -> (is_oob: bool) {
    is_oob = idx < 0 || idx >= len(tape)
    return
}
