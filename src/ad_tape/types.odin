package ad_tape

import "../mat"

// Actual values are at taylor coefficient c0, first derivatives w.r.t. an input is at c1, etc
// Adjoints are derivatives w.r.t. loss function
Layer_Vector :: struct {
    taylor_coefficients: [][]f64,
    adjoints: []f64,
}

Bias_Vector :: struct {
    values: []f64,
    adjoints: []f64,
}

Weight_Matrix :: struct {
    values: mat.Mat,
    adjoints: mat.Mat,
}

// This is just for one value since each Loss function is just a scalar and we don't need the other taylor coefficients for those.
Loss_Value :: struct {
    value: f64,
    adjoint: f64,
}

Linear_Op :: struct {
    input_idx: int,
    weights_idx: int,
    bias_idx: int,
    out_idx: int,
}

Activation_Op :: struct {
    input_idx: int,
    out_idx: int,
}

// This has the same structure of inputs/outputs, but the derivative operations are different
Residual_Calc_Op :: distinct Activation_Op

Sub_Loss_Func :: enum {
    Init_Val,
    Func_Bound_Conditions,
    Periodic_Bound_Conditions,
    Equation_Satisfying,
    Data_Val_Coincidence,
}

Sub_Loss_Calc_Op :: struct {
    input_idx: int,
    out_idx: int,
    sub_loss_type: Sub_Loss_Func,
}

// For the combining of sub-loss values
Loss_Combine_Op :: struct {
    input_indexes: []int,
    out_idx: int,
}

main :: proc() {
    op := Linear_Op{0, 1, 2, 4}
    return
}
