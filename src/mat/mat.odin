package mat

import "base:runtime"

Mat :: struct {
    rows: int,
    cols: int,
    mat: []f32,
}

mat_multiply_right_vec :: proc(mat: Mat, vec: []f32, out_vec: []f32) -> (ok: bool) {
    if mat.rows != len(out_vec) || mat.cols != len(vec) {
        ok = false
        return
    }

    ok = true
    for r in 0..<mat.rows {
    }
    return
}

mat_multiply :: proc{
    mat_multiply_right_vec,
}

mat_get_at :: proc(mat: Mat, row: int, col: int) -> (val: f32, ok: bool) {
}

mat_set_at :: proc(mat: Mat, row: int, col: int, val: f32) -> (ok: bool) {
}

// Maybe also mat_get_row or something that returns a slice that is the desired row
// that might be more efficient?

// multiply the transpose of the matrix by a vector w/o modifying the original
mat_transpose_multiply :: proc(mat: Mat, vec: []f32, out_vec: []f32) -> (ok: bool) {
}

mat_init :: proc(mat: ^Mat) -> (ok: bool, err: runtime.Allocator_Error) {
    if mat.rows <= 0 || mat.cols <= 0 {
        ok = false
        err = runtime.Allocator_Error.None
        return
    }

    mat_slice, make_err := make([]f32, mat.rows*mat.cols)
    mat.mat = mat_slice
    ok = make_err == runtime.Allocator_Error.None
    err = make_err
    return
}

mat_delete :: proc(mat: Mat) -> (err: runtime.Allocator_Error) {
    err = delete(mat.mat)
    return
}

main :: proc() {
    mat := Mat{}
    mat.rows = 20
    mat.cols = 30
    ok, err := mat_init(&mat)
    err = mat_delete(mat)
}
