package lightgbm

import (
	"bufio"
	"encoding/binary"
	"github.com/vernesong/leaves"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"
)

var cpuClock = cpuSeconds
var evidenceSink float64

func evidenceLoad(t testing.TB) (*FeatureTransforms, *leaves.Ensemble) {
	p := os.Getenv("EVIDENCE_MODEL")
	if p == "" {
		t.Skip("EVIDENCE_MODEL unset")
	}
	tf, e := LoadTransformsFromModel(p)
	if e != nil {
		t.Fatal(e)
	}
	if e = tf.ValidateTransforms(MaxFeatureSize); e != nil || !tf.TransformsEnabled || !tf.IsCompatible() {
		t.Fatal("transform", e)
	}
	m, e := leaves.LGEnsembleFromFile(p, false)
	if e != nil {
		t.Fatal(e)
	}
	return tf, m
}
func evidenceRows(t testing.TB, n int) [][31]float64 {
	f, e := os.Open(os.Getenv("EVIDENCE_VEC"))
	if e != nil {
		t.Fatal(e)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	rows := make([][31]float64, n)
	for i := range rows {
		if e = binary.Read(r, binary.LittleEndian, &rows[i]); e != nil {
			t.Fatal(e)
		}
	}
	return rows
}
func TestEvidence(t *testing.T) {
	if os.Getenv("EVIDENCE_MODEL") == "" {
		t.Skip()
	}
	rss := func() {
		raw, _ := os.ReadFile("/proc/self/status")
		for _, line := range strings.Split(string(raw), "\n") {
			if strings.HasPrefix(line, "VmRSS:") || strings.HasPrefix(line, "VmHWM:") {
				t.Log(line)
			}
		}
	}
	rss()
	var a, b runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&a)
	tf, m := evidenceLoad(t)
	runtime.GC()
	runtime.ReadMemStats(&b)
	rss()
	t.Logf("heap=%d loadalloc=%d", int64(b.HeapAlloc)-int64(a.HeapAlloc), b.TotalAlloc-a.TotalAlloc)
	var x [32]float64
	bad := 0
	for _, row := range evidenceRows(t, 100000) {
		copy(x[:30], row[:30])
		got := m.PredictSingle(tf.ApplyTransforms(x[:]), 0)
		if math.Float64bits(got) != math.Float64bits(row[30]) {
			bad++
		}
	}
	if bad > 0 {
		t.Fatalf("bit mismatches %d", bad)
	}
	rss()
	t.Log("100000 exact")
}
func BenchmarkEvidence(b *testing.B) {
	tf, m := evidenceLoad(b)
	rows := evidenceRows(b, 4096)
	var x [32]float64
	b.ReportAllocs()
	startCPU := cpuClock()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copy(x[:30], rows[i%len(rows)][:30])
		evidenceSink = m.PredictSingle(tf.ApplyTransforms(x[:]), 0)
	}
	b.StopTimer()
	b.ReportMetric(100*(cpuClock()-startCPU)/b.Elapsed().Seconds(), "CPU%")
}
