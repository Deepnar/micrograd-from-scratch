# Micrograd From Scratch

A notebook-based reimplementation of a tiny automatic-differentiation engine and fully connected neural network, built from first principles in Python.

This project follows the Micrograd section of Andrej Karpathy's **Neural Networks: Zero to Hero** series. The focus is understanding how computation graphs, reverse-mode autodifferentiation, backpropagation, and gradient descent work—not performance or production use.

## What is implemented

### Scalar autograd engine
- A `Value` class that stores a scalar value, its gradient, and its computation-graph history.
- Operator overloading for addition, subtraction, multiplication, division, and powers.
- Nonlinear operations including `tanh` and `exp`.
- A topological traversal followed by reverse-mode backpropagation.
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
| `micrograd.ipynb` | The implementation, computation-graph examples, MLP, and training loop. |
| `README.md` | Project overview and setup instructions. |

## Getting started

1. Create and activate a Python environment.
2. Install the notebook dependencies:

   ```bash
   python -m pip install jupyter numpy matplotlib graphviz
   ```

3. Install the **Graphviz system application** using your operating system's package manager. The Python `graphviz` package alone may not provide the Graphviz executable used to render diagrams.
4. Start Jupyter:

   ```bash
   jupyter lab micrograd.ipynb
   ```

Run the notebook cells from top to bottom.

## Scope

This is an educational scalar-autograd implementation. It is intentionally small and is not a replacement for PyTorch or a general-purpose tensor/autodiff framework. The notebook makes the mechanics visible so they can be understood and experimented with directly.

## Reference

- Andrej Karpathy — [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) (Micrograd lecture).

This repository is an independent learning implementation inspired by the lecture; it is not the official Micrograd repository.
