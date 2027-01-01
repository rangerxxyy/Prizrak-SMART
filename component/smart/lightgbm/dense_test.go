//go:build linux

package lightgbm

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"github.com/vernesong/leaves"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// Test-only reader for two frozen models, finite inputs, univariate numeric splits.
type denseNode struct {
	cut         float64
	left, right int16
	feature     uint8
}
type denseForest struct {
	roots  []int16
	nodes  []denseNode
	values []float64
}

func loadDense(path string, _ bool) (*denseForest, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	switch fmt.Sprintf("%x", sha256.Sum256(raw)) {
	case "55bd5b50941e0cc9714714bbcca1e86b7d8a971aca030fefd0046400bdba18a9", "9ab65a79ee96807b66fec265dcd2f1b9388dad175d3fa77bbc5073c34797ac3e":
	default:
		return nil, fmt.Errorf("unsupported checkpoint")
	}
	m := &denseForest{make([]int16, 0, 80), make([]denseNode, 0, 2400), make([]float64, 0, 2400)}
	var root, base int
	for _, line := range strings.Split(string(raw), "\n") {
		if line == "end of trees" {
			break
		}
		k, s, _ := strings.Cut(line, "=")
		switch k {
		case "Tree":
			root = len(m.nodes)
			base = len(m.values)
			m.roots = append(m.roots, int16(root))
		case "num_leaves":
			n, _ := strconv.Atoi(s)
			m.nodes = m.nodes[:root+n-1]
		case "split_feature", "threshold", "left_child", "right_child", "leaf_value":
			j := root
			for s != "" {
				var v string
				v, s, _ = strings.Cut(s, " ")
				if v == "" {
					continue
				}
				f, err := strconv.ParseFloat(v, 64)
				if err != nil {
					return nil, err
				}
				if k == "leaf_value" {
					m.values = append(m.values, f)
					continue
				}
				n := &m.nodes[j]
				j++
				child := int16(root + int(f))
				if f < 0 {
					child = int16(int(f) - base)
				}
				switch k {
				case "split_feature":
					n.feature = uint8(f)
				case "threshold":
					n.cut = f
				case "left_child":
					n.left = child
				case "right_child":
					n.right = child
				}
			}
		}
	}
	return m, nil
}
func (m *denseForest) PredictSingle(x []float64, _ int) float64 {
	var sum float64
	for _, i := range m.roots {
		for i >= 0 {
			n := m.nodes[i]
			i = n.left
			if x[n.feature] > n.cut {
				i = n.right
			}
		}
		sum += m.values[^i]
	}
	return sum
}
func denseApply(tf *FeatureTransforms, x []float64) []float64 {
	for _, t := range tf.Transforms {
		tf.applyTransformInPlace(x, t)
	}
	return x
}
func TestDenseReplay(t *testing.T) {
	if os.Getenv("DENSE_ROWS") == "" {
		t.Skip()
	}
	rows := rbLoadRows(t, os.Getenv("DENSE_ROWS"), 0)
	tf, _ := LoadTransformsFromModel("clock")
	a, _ := leaves.LGEnsembleFromFile("local", false)
	b, _ := leaves.LGEnsembleFromFile("clock", false)
	d, err := loadDense("clock", false)
	if err != nil {
		t.Fatal(err)
	}
	limit := len(rows)
	if limit > 15163 {
		limit = 15163
	}
	for _, part := range [][]rbRow{rows[:limit], rows[limit:]} {
		var count [9]int
		var sum float64
		for _, row := range part {
			x := row.f
			z := tf.ApplyTransforms(x)
			p, q := a.PredictSingle(z, 0), b.PredictSingle(z, 0)
			sum += q
			if q < .4 {
				count[8]++
			}
			if math.Float64bits(q) != math.Float64bits(d.PredictSingle(denseApply(tf, append([]float64{}, x...)), 0)) {
				t.Fatal("mismatch")
			}
			if p != q {
				count[7]++
			}
			for i, ok := range []bool{x[0] > .5 && x[0] <= 1.5, x[1] <= .5, x[14] <= .001, x[8] > math.Log1p(.249), x[17] <= .002, x[16] > .5, x[12] >= 0} {
				if !ok {
					break
				}
				count[i]++
			}
		}
		data, _ := json.Marshal(map[string]any{"rows": len(part), "counts": count, "sum": sum})
		fmt.Println("DENSE", string(data))
	}
}
func (m *denseForest) NEstimators() int { return len(m.roots) }
