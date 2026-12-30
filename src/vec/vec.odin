package vec

/*
Some operations done to vectors (slices).
These typically involve accumulating into one of the vectors so that they can be
efficiently used in the forward and backpropagation
*/

// NOTE: Results are in vec_accum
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

vec_element_multiplication :: proc(vec_accum, vec_other: []f64) -> (ok: bool) {
    if len(vec_accum) != len(vec_other) {
        ok = false
        return
    }

    for i in 0..<len(vec_accum) {
        vec_accum[i] *= vec_other[i]
    }
    ok = true
    return
}

vec_set_all :: proc(vec: []f64, val: f64) {
    for i in 0..<len(vec) {
        vec[i] = val
    }
}

vec_zero :: proc(vec: []f64) {
    vec_set_all(vec, 0.)
}

main :: proc() {
    v0 := make([]f64, 20)
    v1 := make([]f64, 20)
    ok := vec_element_addition(v0, v1)
}
