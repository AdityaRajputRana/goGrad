package main

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
)

// Visualise writes the computation graph rooted at n as a Graphviz DOT file in
// ./tmp. If the `dot` binary is installed it also renders an SVG next to it.
func Visualise(n *Node) {
	dir := "./tmp"
	if err := os.MkdirAll(dir, 0755); err != nil {
		fmt.Println("Error while creating directory:", err)
		return
	}
	tempFile, err := os.CreateTemp(dir, "graph-*.dot")
	if err != nil {
		fmt.Println("Error while creating temp file:", err)
		return
	}
	defer tempFile.Close()

	nodes, edges := trace(n)
	fmt.Printf("Printing graph with %d nodes and %d edges\n", len(nodes), len(edges))

	if _, err := tempFile.WriteString(toDot(nodes, edges)); err != nil {
		fmt.Println("Error writing DOT file:", err)
		return
	}

	svgPath := strings.TrimSuffix(tempFile.Name(), ".dot") + ".svg"
	if err := exec.Command("dot", "-Tsvg", tempFile.Name(), "-o", svgPath).Run(); err != nil {
		fmt.Printf("Wrote %s (install Graphviz to render: brew install graphviz)\n", tempFile.Name())
		return
	}
	fmt.Println("Wrote", svgPath)
}

type edge struct{ from, to *Node }

// trace walks the graph once, visiting each node a single time even when it is
// shared by several children.
func trace(root *Node) (nodes []*Node, edges []edge) {
	visited := map[*Node]bool{}
	var walk func(*Node)
	walk = func(n *Node) {
		if visited[n] {
			return
		}
		visited[n] = true
		nodes = append(nodes, n)
		for _, p := range n.parents {
			edges = append(edges, edge{p, n})
			walk(p)
		}
	}
	walk(root)
	return
}

func toDot(nodes []*Node, edges []edge) string {
	var sb strings.Builder
	sb.WriteString("digraph G {\n  rankdir=LR;\n  node [shape=record];\n")
	for _, n := range nodes {
		id := fmt.Sprintf("n%p", n)
		fmt.Fprintf(&sb, "  %q [label=\"{ %s | value %.2f | grad %.2f }\"];\n", id, escape(n.label), n.value, n.grad)
		if n.operator != "" {
			op := id + "_op"
			fmt.Fprintf(&sb, "  %q [label=%q, shape=circle];\n", op, n.operator)
			fmt.Fprintf(&sb, "  %q -> %q;\n", op, id)
		}
	}
	for _, e := range edges {
		target := fmt.Sprintf("n%p", e.to)
		if e.to.operator != "" {
			target += "_op"
		}
		fmt.Fprintf(&sb, "  %q -> %q;\n", fmt.Sprintf("n%p", e.from), target)
	}
	sb.WriteString("}\n")
	return sb.String()
}

func escape(s string) string {
	return strings.NewReplacer("{", "\\{", "}", "\\}", "|", "\\|", "<", "\\<", ">", "\\>", "\"", "\\\"").Replace(s)
}

// VisualiseMLP writes a Graphviz DOT file showing the MLP as layers of neurons
// (inputs -> hidden layers -> output). Edges are labelled with weight values and
// each neuron shows its bias. Renders an SVG too if `dot` is installed.
func VisualiseMLP(m *MLP) {
	dir := "./tmp"
	if err := os.MkdirAll(dir, 0755); err != nil {
		fmt.Println("Error while creating directory:", err)
		return
	}
	f, err := os.CreateTemp(dir, "mlp-*.dot")
	if err != nil {
		fmt.Println("Error while creating temp file:", err)
		return
	}
	defer f.Close()

	if _, err := f.WriteString(mlpToDot(m)); err != nil {
		fmt.Println("Error writing DOT file:", err)
		return
	}

	svgPath := strings.TrimSuffix(f.Name(), ".dot") + ".svg"
	if err := exec.Command("dot", "-Tsvg", f.Name(), "-o", svgPath).Run(); err != nil {
		fmt.Printf("Wrote %s (install Graphviz to render: brew install graphviz)\n", f.Name())
		return
	}
	fmt.Println("Wrote", svgPath)
}

func mlpToDot(m *MLP) string {
	var sb strings.Builder
	sb.WriteString("digraph MLP {\n  rankdir=LR;\n  splines=line;\n  nodeSep=0.4;\n  node [shape=circle];\n")
	if len(m.layers) == 0 {
		sb.WriteString("}\n")
		return sb.String()
	}

	// input layer
	nin := len(m.layers[0].neurons[0].weights)
	sb.WriteString("  subgraph cluster_in {\n    label=\"Input\"; style=dashed;\n")
	for i := 0; i < nin; i++ {
		fmt.Fprintf(&sb, "    in%d [label=\"x%d\", shape=square];\n", i, i)
	}
	sb.WriteString("  }\n")

	prev := make([]string, nin)
	for i := range prev {
		prev[i] = fmt.Sprintf("in%d", i)
	}

	for li, layer := range m.layers {
		name := fmt.Sprintf("Hidden %d", li+1)
		if li == len(m.layers)-1 {
			name = "Output"
		}
		fmt.Fprintf(&sb, "  subgraph cluster_%d {\n    label=%q; style=dashed;\n", li, name)
		cur := make([]string, len(layer.neurons))
		for ni, n := range layer.neurons {
			id := fmt.Sprintf("l%dn%d", li, ni)
			cur[ni] = id
			fmt.Fprintf(&sb, "    %s [label=\"b=%.2f\"];\n", id, n.bias.value)
		}
		sb.WriteString("  }\n")
		for ni, n := range layer.neurons {
			for wi, w := range n.weights {
				fmt.Fprintf(&sb, "  %s -> %s [label=\"%.2f\", fontsize=9];\n", prev[wi], cur[ni], w.value)
			}
		}
		prev = cur
	}
	sb.WriteString("}\n")
	return sb.String()
}
