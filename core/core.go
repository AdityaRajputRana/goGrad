package main

import (
	"fmt"
	"math"
	"math/rand"
)

type Node struct {
	value    float64
	label    string
	parents  []*Node
	operator string
	grad     float64
	backward func()
}

func (n *Node) Add(other *Node) *Node {
	newNode := Node{value: n.value + other.value, parents: []*Node{n, other}, operator: "+"}
	newNode.backward = func() {
		n.grad += newNode.grad
		other.grad += newNode.grad
	}
	return &newNode
}
func (n *Node) Multiply(other *Node) *Node {
	newNode := Node{value: n.value * other.value, parents: []*Node{n, other}, operator: "*"}
	newNode.backward = func() {
		other.grad += n.value * newNode.grad
		n.grad += other.value * newNode.grad
	}
	return &newNode
}

func (n *Node) AddNum(other float64) *Node {
	numNode := Node{value: other}
	return n.Add(&numNode)
}

func (n *Node) MultiplyNum(other float64) *Node {
	numNode := Node{value: other}
	return n.Multiply(&numNode)
}

func (n *Node) Tanh() *Node {
	val := (2 / (1 + math.Exp(-2*n.value))) - 1
	newNode := Node{value: val, parents: []*Node{n}, operator: "Tanh"}
	newNode.backward = func() {
		grad := 1 - val*val
		grad *= newNode.grad
		n.grad += grad
	}
	return &newNode
}

func (n *Node) Square() *Node {
	return n.Multiply(n)
}

func topoSort(n *Node) []*Node {
	visited := map[*Node]bool{}
	var list []*Node
	var walk func(*Node)
	walk = func(n *Node) {
		if visited[n] {
			return
		}
		visited[n] = true
		for _, p := range n.parents {
			walk(p)
		}
		list = append(list, n)
	}
	walk(n)
	return list
}

func Backpropagate(n *Node) {
	nodes := topoSort(n)
	for _, n := range nodes {
		n.grad = 0.0
	}
	n.grad = 1.0
	for i := len(nodes) - 1; i >= 0; i-- {
		if nodes[i].backward != nil {
			nodes[i].backward()
		}
	}
}

type Neuron struct {
	weights []*Node
	bias    *Node
}

func NewNeuron(nin int) *Neuron {
	weights := make([]*Node, nin)
	for i := range weights {
		weights[i] = &Node{value: rand.Float64()*2 - 1, label: "w"}
	}
	return &Neuron{
		weights: weights,
		bias:    &Node{value: rand.Float64()*2 - 1, label: "b"},
	}
}

func (n *Neuron) call(inputs []*Node) *Node {
	if len(inputs) != len(n.weights) {
		panic("wrong number of inputs")
	}

	var node = n.bias
	for i, input := range inputs {
		node = node.Add(input.Multiply(n.weights[i]))
	}

	return node.Tanh()
}

func (n *Neuron) getParameters() []*Node {
	return append(n.weights, n.bias)
}

type Layer struct {
	neurons []*Neuron
}

func NewLayer(nin, nout int) *Layer {
	//nout is just the number of neurons in this layer
	layer := Layer{neurons: make([]*Neuron, nout)}
	for i := range layer.neurons {
		layer.neurons[i] = NewNeuron(nin)
	}
	return &layer
}

func (l *Layer) call(inputs []*Node) []*Node {
	var nodes = make([]*Node, len(l.neurons))
	for i, n := range l.neurons {
		nodes[i] = n.call(inputs)
	}
	return nodes
}

func (l *Layer) getParameters() []*Node {
	var params []*Node
	for _, n := range l.neurons {
		params = append(params, n.getParameters()...)
	}
	return params
}

type MLP struct {
	layers []*Layer
}

func NewMLP(nin int, nNeurons []int) *MLP {
	mlp := MLP{layers: make([]*Layer, len(nNeurons))}
	for i := range mlp.layers {
		in := nin
		if i > 0 {
			in = nNeurons[i-1]
		}
		mlp.layers[i] = NewLayer(in, nNeurons[i])
	}
	return &mlp
}

func (m *MLP) call(inputs []*Node) []*Node {
	for _, l := range m.layers {
		inputs = l.call(inputs)
	}
	return inputs
}

func (m *MLP) getParameters() []*Node {
	var params []*Node
	for _, l := range m.layers {
		params = append(params, l.getParameters()...)
	}
	return params
}

func (m *MLP) gradientDecent(step float64) {
	for _, n := range m.getParameters() {
		n.value -= step * n.grad
	}
}

func main() {

	xs := [][]float64{
		{2.0, 3.0, -1.0},
		{3.0, -1.0, 0.5},
		{0.5, 1.0, 1.0},
		{1.0, 1.0, -1.0},
	}

	ys := []float64{1.0, -1.0, -1.0, 1.0}

	var inputs [][]*Node
	for _, x := range xs {
		var input []*Node
		for _, xi := range x {
			input = append(input, &Node{xi, "", nil, "", 0.0, nil})
		}
		inputs = append(inputs, input)
	}

	mlp := NewMLP(3, []int{3, 3, 1})

	loss := mlp.forward(inputs, ys)

	fmt.Println("Training...")
	for i := 0; i < 50; i++ {
		Backpropagate(loss)
		mlp.gradientDecent(0.01)

		loss = mlp.forward(inputs, ys)
	}

	Visualise(loss)
	VisualiseMLP(mlp)

}

func (mlp *MLP) forward(inputs [][]*Node, ys []float64) *Node {
	var yo []*Node

	for _, x := range inputs {
		yPred := mlp.call(x)
		yo = append(yo, yPred[0])
	}

	loss := yo[0].AddNum(-ys[0]).Square()
	for i := 1; i < len(yo); i++ {
		loss = loss.Add(yo[i].AddNum(-ys[i]).Square())
	}

	fmt.Println("loss:", loss.value)
	return loss
}
