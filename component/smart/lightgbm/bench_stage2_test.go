package lightgbm

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/vernesong/leaves"
)

type parityFile struct {
	RawFeatures         [][]*float64         `json:"raw_features"`
	TransformedFeatures [][]*float64         `json:"transformed_features"`
	Predictions         map[string][]*float64 `json:"predictions"`
}

func stage2Dir(tb testing.TB) string {
	tb.Helper()
	dir := os.Getenv("SMART_STAGE2_DIR")
	if dir == "" {
		tb.Skip("SMART_STAGE2_DIR not set; skipping Stage 2 model benchmark/parity test")
	}
	return dir
}

func toFloat64Row(ptrs []*float64) []float64 {
	out := make([]float64, len(ptrs))
	for i, p := range ptrs {
		if p == nil {
			out[i] = math.NaN()
		} else {
			out[i] = *p
		}
	}
	return out
}

func TestStage2PythonGoParity(t *testing.T) {
	dir := stage2Dir(t)
	raw, err := os.ReadFile(filepath.Join(dir, "parity_vectors.json"))
	if err != nil {
		t.Fatalf("read parity_vectors.json: %v", err)
	}
	var pf parityFile
	if err := json.Unmarshal(raw, &pf); err != nil {
		t.Fatalf("unmarshal parity_vectors.json: %v", err)
	}

	for mname, wantPreds := range pf.Predictions {
		modelPath := filepath.Join(dir, "Model-"+mname+".bin")
		tf, err := LoadTransformsFromModel(modelPath)
		if err != nil {
			t.Fatalf("%s: LoadTransformsFromModel: %v", mname, err)
		}
		if !tf.TransformsEnabled {
			t.Fatalf("%s: expected TransformsEnabled=true", mname)
		}
		ens, err := leaves.LGEnsembleFromFile(modelPath, false)
		if err != nil {
			t.Fatalf("%s: LGEnsembleFromFile: %v", mname, err)
		}

		maxAbsErr := 0.0
		for i, wantPtr := range wantPreds {
			if wantPtr == nil {
				continue
			}
			// Normal rows (first 20 + zero row at index 20): verify Go transforms + leaves == Python
			if i <= 20 {
				row := toFloat64Row(pf.RawFeatures[i])
				transformed := tf.ApplyTransforms(row)
				got := ens.PredictSingle(transformed, 0)
				diff := math.Abs(got - *wantPtr)
				if diff > maxAbsErr {
					maxAbsErr = diff
				}
				if diff > 1e-4 {
					t.Errorf("%s row %d: Go=%.6f vs Python=%.6f (diff=%.6f)", mname, i, got, *wantPtr, diff)
				}
			} else {
				// NaN / Inf boundary rows: must not panic and must return finite float
				row := toFloat64Row(pf.RawFeatures[i])
				transformed := tf.ApplyTransforms(row)
				got := ens.PredictSingle(transformed, 0)
				if math.IsNaN(got) || math.IsInf(got, 0) {
					t.Errorf("%s boundary row %d returned non-finite %v", mname, i, got)
				}
			}
		}
		t.Logf("PARITY OK %-18s trees=%3d max_abs_err=%.8f", mname, ens.NEstimators(), maxAbsErr)
	}
}

func TestStage2LoadMemoryAndSize(t *testing.T) {
	dir := stage2Dir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"pure_lite", filepath.Join(dir, "Model-pure_lite.bin")},
		{"pure_balanced", filepath.Join(dir, "Model-pure_balanced.bin")},
		{"pure_large", filepath.Join(dir, "Model-pure_large.bin")},
		{"corrected_lite", filepath.Join(dir, "Model-corrected_lite.bin")},
		{"corrected_balanced", filepath.Join(dir, "Model-corrected_balanced.bin")},
		{"corrected_large", filepath.Join(dir, "Model-corrected_large.bin")},
	}

	for _, m := range models {
		st, err := os.Stat(m.path)
		if err != nil {
			t.Fatalf("stat %s: %v", m.name, err)
		}
		runtime.GC()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)

		start := time.Now()
		ens, err := leaves.LGEnsembleFromFile(m.path, false)
		loadDur := time.Since(start)
		if err != nil {
			t.Fatalf("load %s: %v", m.name, err)
		}

		runtime.GC()
		runtime.ReadMemStats(&after)
		var heapDelta int64
		if after.HeapAlloc >= before.HeapAlloc {
			heapDelta = int64(after.HeapAlloc - before.HeapAlloc)
		}
		t.Logf("LOAD %-18s file=%.2fMiB trees=%3d load=%v heap_delta=%.2fMiB",
			m.name, float64(st.Size())/(1024*1024), ens.NEstimators(), loadDur, float64(heapDelta)/(1024*1024))
		runtime.KeepAlive(ens)
	}
}

func BenchmarkStage2Inference(b *testing.B) {
	dir := stage2Dir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"pure_lite", filepath.Join(dir, "Model-pure_lite.bin")},
		{"pure_balanced", filepath.Join(dir, "Model-pure_balanced.bin")},
		{"pure_large", filepath.Join(dir, "Model-pure_large.bin")},
		{"corrected_lite", filepath.Join(dir, "Model-corrected_lite.bin")},
		{"corrected_balanced", filepath.Join(dir, "Model-corrected_balanced.bin")},
		{"corrected_large", filepath.Join(dir, "Model-corrected_large.bin")},
	}

	sample := make([]float64, 30)
	sample[0], sample[1], sample[2], sample[3] = 0.5, -0.1, 0.2, 0.1

	for _, m := range models {
		ens, err := leaves.LGEnsembleFromFile(m.path, false)
		if err != nil {
			b.Fatalf("load %s: %v", m.name, err)
		}
		b.Run("single/"+m.name, func(b *testing.B) {
			b.ReportAllocs()
			var sink float64
			for i := 0; i < b.N; i++ {
				sink = ens.PredictSingle(sample, 0)
			}
			_ = sink
		})
		b.Run("parallel/"+m.name, func(b *testing.B) {
			b.ReportAllocs()
			b.RunParallel(func(pb *testing.PB) {
				var sink float64
				for pb.Next() {
					sink = ens.PredictSingle(sample, 0)
				}
				_ = sink
			})
		})
	}
}
