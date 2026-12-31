package nn

import "base:runtime"
import "core:fmt"

import "../mat"
import "../vec"

Neural_Net :: struct {
    input_layer: []f64,
    output_layer: []f64,
    linear_layers: [][]f64,
    activation_layers: [][]f64,
    bias_vectors: [][]f64,
    weight_mats: []mat.Mat,
}

nn_randomize_weights :: proc(nn: ^Neural_Net) -> (ok: bool) {
    if len(nn.weight_mats) < 1 {
        ok = false
        return
    }

    // Check if each matrix is initialized
    for weight_mat in nn.weight_mats {
        if weight_mat.mat == nil {
            ok = false
            return
        }
    }

    for &weight_mat in nn.weight_mats {
        mat.mat_randomize(&weight_mat) or_return
    }

    ok = true
    return
}

/*
Initialize the neural network

Inputs:
- nn: An uninitialized Neural_Net struct that gets modified with the initialized layers
- layer_widths: A slice that contains the following positive integers: [input_width, layer1_width, layer2_width, ..., layerN_width, output_width].
    - There must be at least one layer, so the layer_widths must contain at least three values.

Outputs:
- ok: whether everything was inputed correctly and allocation was successful
- err: the Allocator error if one occurred
*/
nn_make :: proc(nn: ^Neural_Net, layer_widths: []int) -> (ok: bool, err: runtime.Allocator_Error) {
    if len(layer_widths) < 3 {
        ok = false
        return
    }

    for width in layer_widths {
        if width < 1 {
            ok = false
            return
        }
    }

    // Initialize input and output layers
    nn.input_layer, err = make([]f64, layer_widths[0])
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }
    nn.output_layer, err = make([]f64, layer_widths[len(layer_widths)-1])
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }

    // Initialize slices containing all hidden layers, weights, and biases
    hidden_layer_count: int = len(layer_widths)-2
    nn.linear_layers, err = make([][]f64, hidden_layer_count)
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }
    nn.activation_layers, err = make([][]f64, hidden_layer_count)
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }
    nn.bias_vectors, err = make([][]f64, hidden_layer_count+1)
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }
    nn.weight_mats, err = make([]mat.Mat, hidden_layer_count+1)
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }

    // Initialize all the layers with the correct sizes
    for i in 0..<hidden_layer_count {
        nn.linear_layers[i], err = make([]f64, layer_widths[i+1])
        if err != runtime.Allocator_Error.None {
            ok = false
            return
        }
        nn.activation_layers[i], err = make([]f64, layer_widths[i+1])
        if err != runtime.Allocator_Error.None {
            ok = false
            return
        }
        nn.bias_vectors[i], err = make([]f64, layer_widths[i+1])
        if err != runtime.Allocator_Error.None {
            ok = false
            return
        }
        nn.weight_mats[i] = mat.Mat{}
        nn.weight_mats[i].cols = layer_widths[i]
        nn.weight_mats[i].rows = layer_widths[i+1]
        ok, err = mat.mat_init(&nn.weight_mats[i])
        if !ok do return
    }
    // NOTE: initialzing the link between last activation layer and output layer
    nn.bias_vectors[hidden_layer_count], err = make([]f64, layer_widths[hidden_layer_count+1])
    if err != runtime.Allocator_Error.None {
        ok = false
        return
    }
    nn.weight_mats[hidden_layer_count] = mat.Mat{}
    nn.weight_mats[hidden_layer_count].cols = layer_widths[hidden_layer_count]
    nn.weight_mats[hidden_layer_count].rows = layer_widths[hidden_layer_count+1]
    ok, err = mat.mat_init(&nn.weight_mats[hidden_layer_count])
    if !ok do return

    ok = true
    return
}

nn_delete :: proc(nn: ^Neural_Net) -> (err: runtime.Allocator_Error) {
    err = delete(nn.input_layer)
    if err != runtime.Allocator_Error.None {
        return
    }

    err = delete(nn.output_layer)
    if err != runtime.Allocator_Error.None {
        return
    }

    for layer in nn.linear_layers {
        err = delete(layer)
        if err != runtime.Allocator_Error.None {
            return
        }
    }
    err = delete(nn.linear_layers)
    if err != runtime.Allocator_Error.None {
        return
    }

    for layer in nn.activation_layers {
        err = delete(layer)
        if err != runtime.Allocator_Error.None {
            return
        }
    }
    err = delete(nn.activation_layers)
    if err != runtime.Allocator_Error.None {
        return
    }

    for layer in nn.bias_vectors {
        err = delete(layer)
        if err != runtime.Allocator_Error.None {
            return
        }
    }
    err = delete(nn.bias_vectors)
    if err != runtime.Allocator_Error.None {
        return
    }

    for &weight in nn.weight_mats {
        err = mat.mat_delete(&weight)
        if err != runtime.Allocator_Error.None {
            return
        }
    }
    err = delete(nn.weight_mats)
    if err != runtime.Allocator_Error.None {
        return
    }
    return
}

main :: proc() {
    nn := Neural_Net{}
    weights: []int = {4, 3, 2, 1}
    ok, err := nn_make(&nn, weights)
    if !ok {
        fmt.printfln("Not ok with the following allocator error: %v", err)
    } else {
        fmt.printfln("Initialized Neural Net: %v", nn)
    }

    fmt.println()
    ok = nn_randomize_weights(&nn)
    if !ok {
        fmt.println("Error")
    } else {
        fmt.printfln("Weights Randomized Neural Net: %v", nn)
    }

    err = nn_delete(&nn)
}
