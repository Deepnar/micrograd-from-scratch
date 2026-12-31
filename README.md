# Micrograd From Scratch

A notebook-based implementation of a scalar automatic-differentiation engine and fully connected neural network, built from first principles in Python.

The implementation follows the Micrograd lecture in Andrej Karpathy's **Neural Networks: Zero to Hero** series, with a focus on computation graphs, reverse-mode autodifferentiation, backpropagation, and gradient-descent training.

## What is implemented

### Scalar autograd engine
- A `Value` class that stores a scalar value, its gradient, and its computation-graph history.
- Operator overloading for addition, subtraction, multiplication, division, and powers.
- Nonlinear operations including `tanh` and `exp`.
- Topological traversal followed by reverse-mode backpropagation.
- Gradient accumulation when a value contributes to multiple paths in a computation graph.

### Computation-graph visualization
- Graph tracing with Graphviz.
- Visual inspection of values, operations, and gradients.

### Neural network
- `Neuron`, `Layer`, and `MLP` abstractions.
- Fully connected layers with `tanh` activations.
- Parameter collection for training.

### Training example
- A small toy dataset.
- Mean squared error loss.
- Manual gradient reset, backpropagation, and gradient-descent parameter updates.

## Repository contents

| File | Description |
| --- | --- |
| `micrograd.ipynb` | The autograd engine, graph-visualization helpers, MLP, and training example. |
| `README.md` | Project overview and setup instructions. |

## Getting started

Create and activate a Python environment, then install the notebook dependencies:

```bash
python -m pip install jupyter numpy matplotlib graphviz
```

The Python `graphviz` package also requires the **Graphviz system executable** to render computation-graph diagrams. Install Graphviz with your operating system's package manager.

Start the notebook:

```bash
jupyter lab micrograd.ipynb
```

Run the cells from top to bottom.

## Scope

This is a minimal scalar-autograd implementation intended to expose the mechanics of computation graphs and neural-network training. It is not a replacement for PyTorch or a general-purpose tensor/autodiff framework.

## Reference

- Andrej Karpathy — [Micrograd: building a tiny autograd engine](https://www.youtube.com/watch?v=VMj-3S1tku0)

This is an independent implementation inspired by the lecture, not the official Micrograd repository.

## License

The original code in this repository is released under the [MIT License](LICENSE).
