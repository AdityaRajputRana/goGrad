# goGrad

A tiny autograd engine and neural network library in Go, inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).

## Features
- Scalar `Node` values that build a computation graph (`Add`, `Multiply`, `Tanh`, ...)
- Reverse-mode automatic differentiation (backpropagation)
- `Neuron`, `Layer` and `MLP` built on top of the engine
- Graphviz visualisation of computation graphs and of the MLP as layers of neurons

## Run
```sh
cd core
go run .
```

SVG rendering needs [Graphviz](https://graphviz.org/) (`brew install graphviz`); otherwise only `.dot` files are written to `tmp/`.

## Credits
Inspired by Karpathy's lecture "The spelled-out intro to neural networks and backpropagation: building micrograd".
