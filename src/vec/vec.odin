package main

/*
Some operations done to vectors (slices).
These typically involve accumulating into one of the vectors so that they can be
efficiently used in the forward and backpropagation
*/

// NOTE: Adds into vec_accum
vec_element_addition :: proc(vec_accum, vec_other: []f64) -> (ok: bool) {
    if len(vec_accum) != len(vec_other) {
        ok = false
        return
    }

    for i in 0..<len(vec_accum) {
        vec_accum[i] += vec_other[i]
    }
    ok = true
    return
}
