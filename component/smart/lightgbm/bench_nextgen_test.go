package lightgbm

import (
	"bufio"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/vernesong/leaves"
)

func nextgenDir(tb testing.TB) string {
	tb.Helper()
	dir := os.Getenv("SMART_NEXTGEN_DIR")
	if dir == "" {
		tb.Skip("SMART_NEXTGEN_DIR not set; skipping NextGen parity/benchmark test")
	}
	return dir
}

func TestNextGenParity100k(t *testing.T) {
	dir := nextgenDir(t)
	parityFileName := "parity_100k.bin"
	if os.Getenv("SMART_PARITY_PREFIX") == "v12" {
		parityFileName = "parity_v12_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v3" {
		parityFileName = "parity_v3_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v31" {
		parityFileName = "parity_v31_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v4" {
		parityFileName = "parity_v4_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v41" {
		parityFileName = "parity_v41_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v42" {
		parityFileName = "parity_v42_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v43" {
		parityFileName = "parity_v43_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v44" {
		parityFileName = "parity_v44_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v45" {
		parityFileName = "parity_v45_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v46" {
		parityFileName = "parity_v46_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v47" {
		parityFileName = "parity_v47_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v48" {
		parityFileName = "parity_v48_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v49" {
		parityFileName = "parity_v49_100k.bin"
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v491" {
		parityFileName = "parity_v491_100k.bin"
	}
	f, err := os.Open(filepath.Join(dir, parityFileName))
	if err != nil {
		t.Fatalf("open parity_100k.bin: %v", err)
	}
	defer f.Close()

	var nVec, nFeat uint32
	if err := binary.Read(f, binary.LittleEndian, &nVec); err != nil {
		t.Fatalf("read nVec: %v", err)
	}
	if err := binary.Read(f, binary.LittleEndian, &nFeat); err != nil {
		t.Fatalf("read nFeat: %v", err)
	}
	if nVec < 100000 || nFeat != 30 {
		t.Fatalf("unexpected header: nVec=%d nFeat=%d", nVec, nFeat)
	}

	rawAll := make([]float64, int(nVec)*int(nFeat))
	if err := binary.Read(f, binary.LittleEndian, rawAll); err != nil {
		t.Fatalf("read raw features: %v", err)
	}

	modelNames := []string{"nextgen_lite", "nextgen_balanced", "nextgen_quality"}
	if os.Getenv("SMART_PARITY_PREFIX") == "v12" {
		modelNames = []string{"v12_prmc"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v3" {
		modelNames = []string{"v3_lite", "v3_balanced", "v3_quality"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v31" {
		modelNames = []string{"v31_lite"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v4" {
		modelNames = []string{"v4_lite", "v4_balanced", "v4_quality"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v41" {
		modelNames = []string{"v41_lite"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v42" {
		modelNames = []string{"v42_ultralite24", "v42_ultralite32", "v42_lite40", "v42_lite48", "v42_balanced72", "v42_quality128"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v43" {
		modelNames = []string{"v43_lite40", "v43_lite48", "v43_lite56", "v43_balanced72", "v43_quality128"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v44" {
		modelNames = []string{"v44_lite48", "v44_lite56", "v44_lite64", "v44_balanced80", "v44_quality128"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v45" {
		modelNames = []string{"v45_lite48", "v45_lite56", "v45_lite64", "v45_balanced80", "v45_quality128"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v46" {
		modelNames = []string{"v46_lite", "v46_balanced", "v46_quality"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v47" {
		modelNames = []string{"v47_lite", "v47_balanced", "v47_quality"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v48" {
		modelNames = []string{"v48_lite", "v48_balanced", "v48_quality"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v49" {
		modelNames = []string{"v49_lite", "v49_balanced", "v49_quality"}
	} else if os.Getenv("SMART_PARITY_PREFIX") == "v491" {
		modelNames = []string{"v491_lite", "v491_balanced", "v491_quality"}
	}
	for _, mname := range modelNames {
		want := make([]float64, int(nVec))
		if err := binary.Read(f, binary.LittleEndian, want); err != nil {
			t.Fatalf("read preds for %s: %v", mname, err)
		}

		modelPath := filepath.Join(dir, "Model-"+mname+".bin")
		tf, err := LoadTransformsFromModel(modelPath)
		if err != nil {
			t.Fatalf("%s: LoadTransformsFromModel: %v", mname, err)
		}
		ens, err := leaves.LGEnsembleFromFile(modelPath, false)
		if err != nil {
			t.Fatalf("%s: LGEnsembleFromFile: %v", mname, err)
		}

		maxAbs := 0.0
		maxRel := 0.0
		exactIEEE := 0
		rowBuf := make([]float64, int(nFeat))
		for i := 0; i < int(nVec); i++ {
			copy(rowBuf, rawAll[i*int(nFeat):(i+1)*int(nFeat)])
			transformed := tf.ApplyTransforms(rowBuf)
			got := ens.PredictSingle(transformed, 0)
			if math.Float64bits(got) == math.Float64bits(want[i]) {
				exactIEEE++
			}
			absErr := math.Abs(got - want[i])
			relErr := absErr / math.Max(1e-12, math.Abs(want[i]))
			if absErr > maxAbs {
				maxAbs = absErr
			}
			if relErr > maxRel {
				maxRel = relErr
			}
			if absErr > 1e-5 {
				t.Fatalf("%s vec %d: Go=%.9f vs Py=%.9f (abs=%.9f)", mname, i, got, want[i], absErr)
			}
		}

		// Boundary checks: zeros, NaN, +Inf, -Inf
		for _, special := range []float64{0, math.NaN(), math.Inf(1), math.Inf(-1)} {
			for j := range rowBuf {
				rowBuf[j] = special
			}
			got := ens.PredictSingle(tf.ApplyTransforms(rowBuf), 0)
			if math.IsNaN(got) || math.IsInf(got, 0) {
				t.Fatalf("%s special=%v produced non-finite %v", mname, special, got)
			}
		}

		t.Logf("PARITY_100K OK %-18s n=%d trees=%3d exact_ieee754=%d/%d max_abs=%.3e max_rel=%.3e",
			mname, nVec, ens.NEstimators(), exactIEEE, nVec, maxAbs, maxRel)
	}
}

func TestNextGenMemoryAndLoad(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"stage2_pure_lite", filepath.Join(dir, "Model-stage2_pure_lite.bin")},
		{"stage2_pure_balanced", filepath.Join(dir, "Model-stage2_pure_balanced.bin")},
		{"stage2_corrected_balanced", filepath.Join(dir, "Model-stage2_corrected_balanced.bin")},
		{"nextgen_lite", filepath.Join(dir, "Model-nextgen_lite.bin")},
		{"nextgen_balanced", filepath.Join(dir, "Model-nextgen_balanced.bin")},
		{"nextgen_quality", filepath.Join(dir, "Model-nextgen_quality.bin")},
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
		t.Logf("LOAD %-26s file=%.2fMiB trees=%3d load=%v heap_delta=%.2fMiB",
			m.name, float64(st.Size())/(1024*1024), ens.NEstimators(), loadDur, float64(heapDelta)/(1024*1024))
		runtime.KeepAlive(ens)
	}
}

func BenchmarkNextGenInference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"stage2_pure_lite", filepath.Join(dir, "Model-stage2_pure_lite.bin")},
		{"stage2_pure_balanced", filepath.Join(dir, "Model-stage2_pure_balanced.bin")},
		{"stage2_corrected_balanced", filepath.Join(dir, "Model-stage2_corrected_balanced.bin")},
		{"nextgen_lite", filepath.Join(dir, "Model-nextgen_lite.bin")},
		{"nextgen_balanced", filepath.Join(dir, "Model-nextgen_balanced.bin")},
		{"nextgen_quality", filepath.Join(dir, "Model-nextgen_quality.bin")},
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

func readLinuxRSSKB() (vmRSS int64, vmHWM int64) {
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return -1, -1
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "VmRSS:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				vmRSS, _ = strconv.ParseInt(fields[1], 10, 64)
			}
		} else if strings.HasPrefix(line, "VmHWM:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				vmHWM, _ = strconv.ParseInt(fields[1], 10, 64)
			}
		}
	}
	return vmRSS, vmHWM
}

func TestNextGenV42MemoryAndLoad(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v42_ultralite24", filepath.Join(dir, "Model-v42_ultralite24.bin")},
		{"v42_ultralite32", filepath.Join(dir, "Model-v42_ultralite32.bin")},
		{"v42_lite40", filepath.Join(dir, "Model-v42_lite40.bin")},
		{"v42_lite48", filepath.Join(dir, "Model-v42_lite48.bin")},
		{"v42_balanced72", filepath.Join(dir, "Model-v42_balanced72.bin")},
		{"v42_quality128", filepath.Join(dir, "Model-v42_quality128.bin")},
	}

	for _, m := range models {
		st, err := os.Stat(m.path)
		if err != nil {
			t.Fatalf("stat %s: %v", m.name, err)
		}
		runtime.GC()
		var before, peak, after runtime.MemStats
		runtime.ReadMemStats(&before)
		start := time.Now()
		ens, err := leaves.LGEnsembleFromFile(m.path, false)
		loadDur := time.Since(start)
		if err != nil {
			t.Fatalf("load %s: %v", m.name, err)
		}
		runtime.ReadMemStats(&peak)
		runtime.GC()
		runtime.ReadMemStats(&after)
		rssKB, hwmKB := readLinuxRSSKB()

		retainedHeap := int64(0)
		if after.HeapAlloc >= before.HeapAlloc {
			retainedHeap = int64(after.HeapAlloc - before.HeapAlloc)
		}
		peakAlloc := int64(0)
		if peak.TotalAlloc >= before.TotalAlloc {
			peakAlloc = int64(peak.TotalAlloc - before.TotalAlloc)
		}
		t.Logf("V42_MEM %-18s file=%8dB trees=%3d load=%-10v retained_heap=%8dB peak_alloc=%10dB rss=%dKB hwm=%dKB",
			m.name, st.Size(), ens.NEstimators(), loadDur, retainedHeap, peakAlloc, rssKB, hwmKB)
		runtime.KeepAlive(ens)
	}
}

func BenchmarkNextGenV42Inference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v42_ultralite24", filepath.Join(dir, "Model-v42_ultralite24.bin")},
		{"v42_ultralite32", filepath.Join(dir, "Model-v42_ultralite32.bin")},
		{"v42_lite40", filepath.Join(dir, "Model-v42_lite40.bin")},
		{"v42_lite48", filepath.Join(dir, "Model-v42_lite48.bin")},
		{"v42_balanced72", filepath.Join(dir, "Model-v42_balanced72.bin")},
		{"v42_quality128", filepath.Join(dir, "Model-v42_quality128.bin")},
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


func TestNextGenV43MemWorker(t *testing.T) {
	modelPath := os.Getenv("SMART_MEM_MODEL_PATH")
	modelName := os.Getenv("SMART_MEM_MODEL_NAME")
	if modelPath == "" || modelName == "" {
		t.Skip("worker helper; invoked by TestNextGenV43IsolatedMemory")
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		t.Fatalf("stat %s: %v", modelName, err)
	}
	runtime.GC()
	var before, peak, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	ens, err := leaves.LGEnsembleFromFile(modelPath, false)
	loadDur := time.Since(start)
	if err != nil {
		t.Fatalf("load %s: %v", modelName, err)
	}
	runtime.ReadMemStats(&peak)
	runtime.GC()
	runtime.ReadMemStats(&after)
	rssKB, hwmKB := readLinuxRSSKB()

	retainedHeap := int64(0)
	if after.HeapAlloc >= before.HeapAlloc {
		retainedHeap = int64(after.HeapAlloc - before.HeapAlloc)
	}
	peakHeap := int64(0)
	if peak.HeapAlloc >= before.HeapAlloc {
		peakHeap = int64(peak.HeapAlloc - before.HeapAlloc)
	}
	cumAlloc := int64(0)
	if peak.TotalAlloc >= before.TotalAlloc {
		cumAlloc = int64(peak.TotalAlloc - before.TotalAlloc)
	}
	t.Logf("V43_ISO_MEM %-18s file=%8dB trees=%3d load=%-10v retained_heap=%8dB peak_heap=%8dB cum_alloc=%10dB rss=%dKB peak_rss=%dKB",
		modelName, st.Size(), ens.NEstimators(), loadDur, retainedHeap, peakHeap, cumAlloc, rssKB, hwmKB)
	runtime.KeepAlive(ens)
}

func TestNextGenV43IsolatedMemory(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v42_quality128", filepath.Join(dir, "Model-v42_quality128.bin")},
		{"v43_lite40", filepath.Join(dir, "Model-v43_lite40.bin")},
		{"v43_lite48", filepath.Join(dir, "Model-v43_lite48.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v43_balanced72", filepath.Join(dir, "Model-v43_balanced72.bin")},
		{"v43_quality128", filepath.Join(dir, "Model-v43_quality128.bin")},
	}
	for _, m := range models {
		cmd := exec.Command(os.Args[0], "-test.v", "-test.run=^TestNextGenV43MemWorker$")
		cmd.Env = append(os.Environ(),
			"SMART_MEM_MODEL_NAME="+m.name,
			"SMART_MEM_MODEL_PATH="+m.path,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("subprocess %s failed: %v\n%s", m.name, err, string(out))
		}
		for _, line := range strings.Split(string(out), "\n") {
			if strings.Contains(line, "V43_ISO_MEM") {
				t.Log(strings.TrimSpace(line))
			}
		}
	}
}

func BenchmarkNextGenV43Inference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v42_quality128", filepath.Join(dir, "Model-v42_quality128.bin")},
		{"v43_lite40", filepath.Join(dir, "Model-v43_lite40.bin")},
		{"v43_lite48", filepath.Join(dir, "Model-v43_lite48.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v43_balanced72", filepath.Join(dir, "Model-v43_balanced72.bin")},
		{"v43_quality128", filepath.Join(dir, "Model-v43_quality128.bin")},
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


func TestNextGenV44MemWorker(t *testing.T) {
	modelPath := os.Getenv("SMART_MEM_MODEL_PATH")
	modelName := os.Getenv("SMART_MEM_MODEL_NAME")
	if modelPath == "" || modelName == "" {
		t.Skip("worker helper; invoked by TestNextGenV44IsolatedMemory")
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		t.Fatalf("stat %s: %v", modelName, err)
	}
	runtime.GC()
	var before, peak, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	ens, err := leaves.LGEnsembleFromFile(modelPath, false)
	loadDur := time.Since(start)
	if err != nil {
		t.Fatalf("load %s: %v", modelName, err)
	}
	runtime.ReadMemStats(&peak)
	runtime.GC()
	runtime.ReadMemStats(&after)
	rssKB, hwmKB := readLinuxRSSKB()

	retainedHeap := int64(0)
	if after.HeapAlloc >= before.HeapAlloc {
		retainedHeap = int64(after.HeapAlloc - before.HeapAlloc)
	}
	peakLiveHeap := int64(0)
	if peak.HeapAlloc >= before.HeapAlloc {
		peakLiveHeap = int64(peak.HeapAlloc - before.HeapAlloc)
	}
	heapInuseDelta := int64(0)
	if peak.HeapInuse >= before.HeapInuse {
		heapInuseDelta = int64(peak.HeapInuse - before.HeapInuse)
	}
	cumAlloc := int64(0)
	if peak.TotalAlloc >= before.TotalAlloc {
		cumAlloc = int64(peak.TotalAlloc - before.TotalAlloc)
	}
	t.Logf("V44_ISO_MEM %-18s file=%8dB trees=%3d load=%-10v retained_heap=%8dB peak_live_heap=%8dB heap_inuse_d=%8dB cum_alloc=%10dB rss=%dKB peak_rss=%dKB",
		modelName, st.Size(), ens.NEstimators(), loadDur, retainedHeap, peakLiveHeap, heapInuseDelta, cumAlloc, rssKB, hwmKB)
	runtime.KeepAlive(ens)
}

func TestNextGenV44IsolatedMemory(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v44_lite48", filepath.Join(dir, "Model-v44_lite48.bin")},
		{"v44_lite56", filepath.Join(dir, "Model-v44_lite56.bin")},
		{"v44_lite64", filepath.Join(dir, "Model-v44_lite64.bin")},
		{"v44_balanced80", filepath.Join(dir, "Model-v44_balanced80.bin")},
		{"v44_quality128", filepath.Join(dir, "Model-v44_quality128.bin")},
	}
	for _, m := range models {
		cmd := exec.Command(os.Args[0], "-test.v", "-test.run=^TestNextGenV44MemWorker$")
		cmd.Env = append(os.Environ(),
			"SMART_MEM_MODEL_NAME="+m.name,
			"SMART_MEM_MODEL_PATH="+m.path,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("subprocess %s failed: %v\n%s", m.name, err, string(out))
		}
		for _, line := range strings.Split(string(out), "\n") {
			if strings.Contains(line, "V44_ISO_MEM") {
				t.Log(strings.TrimSpace(line))
			}
		}
	}
}

func BenchmarkNextGenV44Inference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v44_lite48", filepath.Join(dir, "Model-v44_lite48.bin")},
		{"v44_lite56", filepath.Join(dir, "Model-v44_lite56.bin")},
		{"v44_lite64", filepath.Join(dir, "Model-v44_lite64.bin")},
		{"v44_balanced80", filepath.Join(dir, "Model-v44_balanced80.bin")},
		{"v44_quality128", filepath.Join(dir, "Model-v44_quality128.bin")},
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


func TestNextGenV45IsolatedMemory(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v44_balanced80", filepath.Join(dir, "Model-v44_balanced80.bin")},
		{"v45_lite48", filepath.Join(dir, "Model-v45_lite48.bin")},
		{"v45_lite56", filepath.Join(dir, "Model-v45_lite56.bin")},
		{"v45_lite64", filepath.Join(dir, "Model-v45_lite64.bin")},
		{"v45_balanced80", filepath.Join(dir, "Model-v45_balanced80.bin")},
		{"v45_quality128", filepath.Join(dir, "Model-v45_quality128.bin")},
	}
	for _, m := range models {
		cmd := exec.Command(os.Args[0], "-test.v", "-test.run=^TestNextGenV44MemWorker$")
		cmd.Env = append(os.Environ(),
			"SMART_MEM_MODEL_NAME="+m.name,
			"SMART_MEM_MODEL_PATH="+m.path,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("subprocess %s failed: %v\n%s", m.name, err, string(out))
		}
		for _, line := range strings.Split(string(out), "\n") {
			if strings.Contains(line, "V44_ISO_MEM") {
				t.Log(strings.TrimSpace(line))
			}
		}
	}
}

func BenchmarkNextGenV45Inference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v44_balanced80", filepath.Join(dir, "Model-v44_balanced80.bin")},
		{"v45_lite48", filepath.Join(dir, "Model-v45_lite48.bin")},
		{"v45_lite56", filepath.Join(dir, "Model-v45_lite56.bin")},
		{"v45_lite64", filepath.Join(dir, "Model-v45_lite64.bin")},
		{"v45_balanced80", filepath.Join(dir, "Model-v45_balanced80.bin")},
		{"v45_quality128", filepath.Join(dir, "Model-v45_quality128.bin")},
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


func TestNextGenV46IsolatedMemory(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v45_balanced80", filepath.Join(dir, "Model-v45_balanced80.bin")},
		{"v46_lite", filepath.Join(dir, "Model-v46_lite.bin")},
		{"v46_balanced", filepath.Join(dir, "Model-v46_balanced.bin")},
		{"v46_quality", filepath.Join(dir, "Model-v46_quality.bin")},
	}
	for _, m := range models {
		cmd := exec.Command(os.Args[0], "-test.v", "-test.run=^TestNextGenV44MemWorker$")
		cmd.Env = append(os.Environ(),
			"SMART_MEM_MODEL_NAME="+m.name,
			"SMART_MEM_MODEL_PATH="+m.path,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("subprocess %s failed: %v\n%s", m.name, err, string(out))
		}
		for _, line := range strings.Split(string(out), "\n") {
			if strings.Contains(line, "V44_ISO_MEM") {
				t.Log(strings.TrimSpace(line))
			}
		}
	}
}

func BenchmarkNextGenV46Inference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v41_lite", filepath.Join(dir, "Model-v41_lite.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v45_balanced80", filepath.Join(dir, "Model-v45_balanced80.bin")},
		{"v46_lite", filepath.Join(dir, "Model-v46_lite.bin")},
		{"v46_balanced", filepath.Join(dir, "Model-v46_balanced.bin")},
		{"v46_quality", filepath.Join(dir, "Model-v46_quality.bin")},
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


func TestNextGenV47IsolatedMemory(t *testing.T) {
	dir := nextgenDir(t)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v47_lite", filepath.Join(dir, "Model-v47_lite.bin")},
		{"v47_balanced", filepath.Join(dir, "Model-v47_balanced.bin")},
		{"v47_quality", filepath.Join(dir, "Model-v47_quality.bin")},
	}
	for _, m := range models {
		cmd := exec.Command(os.Args[0], "-test.v", "-test.run=^TestNextGenV44MemWorker$")
		cmd.Env = append(os.Environ(),
			"SMART_MEM_MODEL_NAME="+m.name,
			"SMART_MEM_MODEL_PATH="+m.path,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("subprocess %s failed: %v\n%s", m.name, err, string(out))
		}
		for _, line := range strings.Split(string(out), "\n") {
			if strings.Contains(line, "V44_ISO_MEM") {
				t.Log(strings.TrimSpace(line))
			}
		}
	}
}

func BenchmarkNextGenV47Inference(b *testing.B) {
	dir := nextgenDir(b)
	models := []struct {
		name string
		path string
	}{
		{"original_teacher", filepath.Join(dir, "Model-large.bin")},
		{"v43_lite56", filepath.Join(dir, "Model-v43_lite56.bin")},
		{"v47_lite", filepath.Join(dir, "Model-v47_lite.bin")},
		{"v47_balanced", filepath.Join(dir, "Model-v47_balanced.bin")},
		{"v47_quality", filepath.Join(dir, "Model-v47_quality.bin")},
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
