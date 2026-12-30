package mat

import "base:runtime"
import "core:math"
import "core:math/rand"

/*
This is a basic library for matrix operations for my NN.

So that it can be used for gradient descent, matrices are updated with
addition instead of assignment so that results can be accumulated.
So, matrices/vectors should be zero-initialized when needed.
*/

Mat :: struct {
    rows: int,
    cols: int,
    mat: []f64,
}

// TODO: One day replace this with faster matrix multiply algorithm
mat_multiply_right_vec :: proc(mat: Mat, vec: []f64, out_vec: []f64) -> (ok: bool) {
    if mat.rows != len(out_vec) || mat.cols != len(vec) || mat.mat == nil {
        ok = false
        return
    }

    for r in 0..<mat.rows {
        row := mat_get_row(mat, r) or_return
        accum: f64 = 0.0
        for c in 0..<mat.cols {
            accum += vec[c] * row[c]
        }
        out_vec[r] += accum
    }
    ok = true
    return
}

mat_multiply_col_vec_row_vec :: proc(col_vec: []f64, row_vec: []f64, out_mat: Mat) -> (ok: bool) {
    if out_mat.rows != len(col_vec) || out_mat.cols != len(row_vec) || out_mat.mat == nil {
        ok = false
        return
    }

    for r in 0..<out_mat.rows {
        row := mat_get_row(out_mat, r) or_return
        for c in 0..<out_mat.cols {
            row[c] += col_vec[r] * row_vec[c]
        }
    }
    ok = true
    return
}

mat_multiply :: proc{
    mat_multiply_right_vec,
    mat_multiply_col_vec_row_vec,
}

// multiply the transpose of the matrix by a vector w/o modifying the original matrix
// accumulates into the output vector, does not assume that it is cleared so that it can
// be easily used in backpropagation accumulation
mat_transpose_multiply :: proc(mat: Mat, vec: []f64, out_vec: []f64) -> (ok: bool) {
    if mat.rows != len(vec) || mat.cols != len(out_vec) || mat.mat == nil {
        ok = false
        return
    }

    for r in 0..<mat.rows {
        row := mat_get_row(mat, r) or_return
        for c in 0..<mat.cols {
            out_vec[c] += row[c]*vec[r]
        }
    }
    ok = true
    return
}

mat_get_at :: proc(mat: Mat, row: int, col: int) -> (val: f64, ok: bool) {
    if row > mat.rows-1 || row < 0 || col > mat.cols-1 || col < 0 || mat.mat == nil {
        ok = false
        return
    }

    ok = true
    val = mat.mat[mat.cols*row + col]
    return
}

mat_set_at :: proc(mat: ^Mat, row: int, col: int, val: f64) -> (ok: bool) {
    if row > mat.rows-1 || row < 0 || col > mat.cols-1 || col < 0 || mat.mat == nil {
        ok = false
        return
    }

    ok = true
    mat.mat[mat.cols*row + col] = val
    return
}

mat_get_row :: proc(mat: Mat, row: int) -> (row_slice: []f64, ok: bool) {
    if row > mat.rows-1 || row < 0 || mat.mat == nil {
        ok = false
        return
    }

    ok = true
    row_slice = mat.mat[mat.cols*row : mat.cols*(row+1)]
    return
}

mat_zero :: proc(mat: ^Mat) -> (ok: bool) {
    for r in 0..<mat.rows {
        row := mat_get_row(mat^, r) or_return
        for c in 0..<mat.cols {
            row[c] = 0.
        }
    }
    ok = true
    return
}

mat_randomize :: proc(mat: ^Mat) -> (ok: bool) {
    // Randomizing with Glorot/Xavier Initialization
    n_min_1 := mat.cols
    n_plus_1 := mat.rows
    bound: f64 = math.sqrt(6/(f64(n_min_1) + f64(n_plus_1)))
    for r in 0..<mat.rows {
        row := mat_get_row(mat^, r) or_return
        for c in 0..<mat.cols {
            row[c] = rand.float64_range(-1.*bound, bound)
        }
    }
    ok = true
    return
}

mat_init :: proc(mat: ^Mat) -> (ok: bool, err: runtime.Allocator_Error) {
    if mat.rows <= 0 || mat.cols <= 0 {
        ok = false
        err = runtime.Allocator_Error.None
        return
    }

    mat_slice, make_err := make([]f64, mat.rows*mat.cols)
    mat.mat = mat_slice
    ok = make_err == runtime.Allocator_Error.None
    err = make_err
    return
}

mat_delete :: proc(mat: ^Mat) -> (err: runtime.Allocator_Error) {
    err = delete(mat.mat)
    return
}

main :: proc() {
    mat := Mat{}
    mat.rows = 20
    mat.cols = 30
    ok, err := mat_init(&mat)
    err = mat_delete(&mat)
}
