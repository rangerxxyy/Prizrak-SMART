//go:build linux

package lightgbm

// On-device benchmark for comparing LightGBM models on real router hardware.
//
// Perf mode  (one model per process => isolated RSS):
//   RB_MODEL=/path/Model.bin RB_CSV=/path/smart_weight_data.csv RB_SOAK_SEC=60 \
//   ./lightgbm.test -test.run '^TestRouterBenchPerf$' -test.v
// Agree mode (all models in one process, real feature rows from the router):
//   RB_MODELS=large=/p/Model-large.bin,v11=/p/v11.bin,v12=/p/v12.bin RB_CSV=... \
//   ./lightgbm.test -test.run '^TestRouterBenchAgree$' -test.v
//
// Inputs are real feature rows recorded by SMART on the device. There are NO
// ground-truth quality labels in that CSV, so "agree" mode reports model
// differences (rank agreement, threshold flips), not absolute selection quality.

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/vernesong/leaves"
)

const rbAllowed = 0.4

type rbRow struct {
	f      []float64
	group  string
	node   string
	weight float64
}

func rbLoadRows(tb testing.TB, path string, limit int) []rbRow {
	tb.Helper()
	fh, err := os.Open(path)
	if err != nil {
		tb.Fatalf("open csv: %v", err)
	}
	defer fh.Close()
	r := csv.NewReader(fh)
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	hdr, err := r.Read()
	if err != nil {
		tb.Fatalf("csv header: %v", err)
	}
	idx := map[string]int{}
	for i, h := range hdr {
		idx[strings.TrimSpace(h)] = i
	}
	gi, ok1 := idx["group_name"]
	ni, ok2 := idx["node_name"]
	wi, ok3 := idx["weight"]
	if !ok1 || !ok2 || !ok3 {
		tb.Fatalf("csv lacks group_name/node_name/weight columns")
	}
	var rows []rbRow
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil || len(rec) <= wi || len(rec) < 30 {
			continue
		}
		f := make([]float64, 30)
		good := true
		for i := 0; i < 30; i++ {
			v, e := strconv.ParseFloat(strings.TrimSpace(rec[i]), 64)
			if e != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				good = false
				break
			}
			f[i] = v
		}
		if !good {
			continue
		}
		w, _ := strconv.ParseFloat(strings.TrimSpace(rec[wi]), 64)
		rows = append(rows, rbRow{f: f, group: rec[gi], node: rec[ni], weight: w})
		if limit > 0 && len(rows) >= limit {
			break
		}
	}
	if len(rows) == 0 {
		tb.Fatalf("no usable rows in %s", path)
	}
	return rows
}

func rbPct(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return math.NaN()
	}
	i := int(math.Ceil(p/100*float64(len(sorted)))) - 1
	if i < 0 {
		i = 0
	}
	if i >= len(sorted) {
		i = len(sorted) - 1
	}
	return sorted[i]
}

func rbCPUns() int64 {
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		return 0
	}
	return ru.Utime.Nano() + ru.Stime.Nano()
}

type rbPerfResult struct {
	Model            string  `json:"model"`
	Bytes            int64   `json:"bytes"`
	Rows             int     `json:"rows"`
	GOARCH           string  `json:"goarch"`
	GOMAXPROCS       int     `json:"gomaxprocs"`
	LoadMs           float64 `json:"load_ms"`
	RSSBeforeKB      int64   `json:"rss_before_kb"`
	RSSAfterLoadKB   int64   `json:"rss_after_load_gc_kb"`
	RSSDeltaKB       int64   `json:"rss_delta_kb"`
	HeapRetainedKB   float64 `json:"go_heap_retained_kb"`
	MeanNs           float64 `json:"mean_ns_batched"`
	TimerMeanNs      float64 `json:"mean_ns_timed"`
	MedianNs         float64 `json:"median_ns_timed"`
	P95Ns            float64 `json:"p95_ns_timed"`
	P99Ns            float64 `json:"p99_ns_timed"`
	TimerOverheadNs  float64 `json:"timer_overhead_ns"`
	AllocsFull       float64 `json:"allocs_per_op_transform_predict"`
	AllocsPredict    float64 `json:"allocs_per_op_predict_only"`
	Thr1PerSec       float64 `json:"throughput_1g_per_sec"`
	Thr4PerSec       float64 `json:"throughput_4g_per_sec"`
	CPUnsPerPredict  float64 `json:"cpu_ns_per_predict_1g"`
	SoakSec          int     `json:"soak_sec"`
	SoakPredictions  int64   `json:"soak_predictions"`
	SoakRSSStartKB   int64   `json:"soak_rss_start_kb"`
	SoakRSSEndKB     int64   `json:"soak_rss_end_kb"`
	SoakRSSPeakKB    int64   `json:"soak_rss_peak_kb"`
	SoakHeapStartKB  float64 `json:"soak_heap_start_kb"`
	SoakHeapEndKB    float64 `json:"soak_heap_end_kb"`
	SoakGCs          uint32  `json:"soak_num_gc"`
	SoakDriftPredHex string  `json:"soak_checksum_stable"`
	NonFinite        int     `json:"non_finite_outputs"`
}

func TestRouterBenchPerf(t *testing.T) {
	model := os.Getenv("RB_MODEL")
	csvPath := os.Getenv("RB_CSV")
	if model == "" || csvPath == "" {
		t.Skip("RB_MODEL / RB_CSV not set")
	}
	rows := rbLoadRows(t, csvPath, 2000)
	st, err := os.Stat(model)
	if err != nil {
		t.Fatal(err)
	}

	runtime.GC()
	debug.FreeOSMemory()
	rss0, _ := readLinuxRSSKB()
	var m0 runtime.MemStats
	runtime.ReadMemStats(&m0)

	t0 := time.Now()
	tf, err := LoadTransformsFromModel(model)
	if err != nil {
		t.Fatalf("transforms: %v", err)
	}
	ens, err := leaves.LGEnsembleFromFile(model, false)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	load := time.Since(t0)

	runtime.GC()
	runtime.GC()
	debug.FreeOSMemory()
	rss1, _ := readLinuxRSSKB()
	var m1 runtime.MemStats
	runtime.ReadMemStats(&m1)

	res := rbPerfResult{
		Model: model, Bytes: st.Size(), Rows: len(rows), GOARCH: runtime.GOARCH,
		GOMAXPROCS: runtime.GOMAXPROCS(0), LoadMs: float64(load.Microseconds()) / 1000,
		RSSBeforeKB: rss0, RSSAfterLoadKB: rss1, RSSDeltaKB: rss1 - rss0,
		HeapRetainedKB: (float64(m1.HeapAlloc) - float64(m0.HeapAlloc)) / 1024,
	}

	buf := make([]float64, 30)
	predict := func(r *rbRow) float64 {
		copy(buf, r.f)
		return ens.PredictSingle(tf.ApplyTransforms(buf), 0)
	}
	// Warm-up
	for p := 0; p < 3; p++ {
		for i := range rows {
			_ = predict(&rows[i])
		}
	}
	// Timer overhead
	{
		const n = 200000
		var sink int64
		s := time.Now()
		for i := 0; i < n; i++ {
			a := time.Now()
			sink += time.Since(a).Nanoseconds()
		}
		_ = sink
		res.TimerOverheadNs = float64(time.Since(s).Nanoseconds()) / n
	}
	// Batched mean (no per-call timer)
	{
		const passes = 30
		var sink float64
		s := time.Now()
		for p := 0; p < passes; p++ {
			for i := range rows {
				sink += predict(&rows[i])
			}
		}
		res.MeanNs = float64(time.Since(s).Nanoseconds()) / float64(passes*len(rows))
		if math.IsNaN(sink) || math.IsInf(sink, 0) {
			res.NonFinite++
		}
	}
	// Per-call timed distribution
	{
		const passes = 20
		samples := make([]float64, 0, passes*len(rows))
		var sum float64
		for p := 0; p < passes; p++ {
			for i := range rows {
				a := time.Now()
				v := predict(&rows[i])
				d := float64(time.Since(a).Nanoseconds())
				if math.IsNaN(v) || math.IsInf(v, 0) {
					res.NonFinite++
				}
				samples = append(samples, d)
				sum += d
			}
		}
		sort.Float64s(samples)
		res.TimerMeanNs = sum / float64(len(samples))
		res.MedianNs = rbPct(samples, 50)
		res.P95Ns = rbPct(samples, 95)
		res.P99Ns = rbPct(samples, 99)
	}
	// Allocations
	{
		r := &rows[0]
		res.AllocsFull = testing.AllocsPerRun(2000, func() { _ = predict(r) })
		pre := tf.ApplyTransforms(append([]float64(nil), r.f...))
		res.AllocsPredict = testing.AllocsPerRun(2000, func() { _ = ens.PredictSingle(pre, 0) })
	}
	// Throughput + CPU
	runFor := func(goroutines int, d time.Duration) (float64, float64) {
		var cnt int64
		stop := time.Now().Add(d)
		cpu0 := rbCPUns()
		var wg sync.WaitGroup
		s := time.Now()
		for g := 0; g < goroutines; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				local := make([]float64, 30)
				var n int64
				for time.Now().Before(stop) {
					for k := 0; k < 256; k++ {
						r := &rows[(int(n)+g*131+k)%len(rows)]
						copy(local, r.f)
						_ = ens.PredictSingle(tf.ApplyTransforms(local), 0)
						n++
					}
				}
				atomic.AddInt64(&cnt, n)
			}(g)
		}
		wg.Wait()
		el := time.Since(s).Seconds()
		cpu := float64(rbCPUns() - cpu0)
		return float64(cnt) / el, cpu / float64(cnt)
	}
	res.Thr1PerSec, res.CPUnsPerPredict = runFor(1, 3*time.Second)
	res.Thr4PerSec, _ = runFor(4, 3*time.Second)

	// Soak: continuous scoring, RSS/heap drift and output stability.
	if secs, _ := strconv.Atoi(os.Getenv("RB_SOAK_SEC")); secs > 0 {
		res.SoakSec = secs
		checksum := func() uint64 {
			var h uint64 = 1469598103934665603
			for i := 0; i < len(rows) && i < 256; i++ {
				h ^= math.Float64bits(predict(&rows[i]))
				h *= 1099511628211
			}
			return h
		}
		c0 := checksum()
		runtime.GC()
		var ms0, ms1 runtime.MemStats
		runtime.ReadMemStats(&ms0)
		res.SoakRSSStartKB, _ = readLinuxRSSKB()
		res.SoakHeapStartKB = float64(ms0.HeapAlloc) / 1024
		res.SoakRSSPeakKB = res.SoakRSSStartKB
		end := time.Now().Add(time.Duration(secs) * time.Second)
		nextSample := time.Now().Add(5 * time.Second)
		var n int64
		for time.Now().Before(end) {
			for k := 0; k < 1024; k++ {
				_ = predict(&rows[int(n)%len(rows)])
				n++
			}
			if time.Now().After(nextSample) {
				if rss, _ := readLinuxRSSKB(); rss > res.SoakRSSPeakKB {
					res.SoakRSSPeakKB = rss
				}
				nextSample = time.Now().Add(5 * time.Second)
			}
		}
		res.SoakPredictions = n
		runtime.GC()
		runtime.ReadMemStats(&ms1)
		res.SoakRSSEndKB, _ = readLinuxRSSKB()
		res.SoakHeapEndKB = float64(ms1.HeapAlloc) / 1024
		res.SoakGCs = ms1.NumGC - ms0.NumGC
		if checksum() == c0 {
			res.SoakDriftPredHex = "identical"
		} else {
			res.SoakDriftPredHex = "CHANGED"
		}
	}
	js, _ := json.Marshal(res)
	fmt.Printf("RB_PERF %s\n", js)
}

// ---------------------------------------------------------------- agree mode

type rbModel struct {
	name string
	tf   *FeatureTransforms
	ens  *leaves.Ensemble
}

func rbRanks(x []float64) []float64 {
	n := len(x)
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return x[idx[a]] < x[idx[b]] })
	rk := make([]float64, n)
	for i := 0; i < n; {
		j := i
		for j+1 < n && x[idx[j+1]] == x[idx[i]] {
			j++
		}
		avg := float64(i+j)/2 + 1
		for k := i; k <= j; k++ {
			rk[idx[k]] = avg
		}
		i = j + 1
	}
	return rk
}

func rbSpearman(a, b []float64) float64 {
	if len(a) < 3 {
		return math.NaN()
	}
	ra, rb := rbRanks(a), rbRanks(b)
	var ma, mb float64
	for i := range ra {
		ma += ra[i]
		mb += rb[i]
	}
	ma /= float64(len(ra))
	mb /= float64(len(rb))
	var num, da, db float64
	for i := range ra {
		num += (ra[i] - ma) * (rb[i] - mb)
		da += (ra[i] - ma) * (ra[i] - ma)
		db += (rb[i] - mb) * (rb[i] - mb)
	}
	if da == 0 || db == 0 {
		return math.NaN()
	}
	return num / math.Sqrt(da*db)
}

func rbClean(v float64) interface{} {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return v
}

func rbStats(x []float64) map[string]interface{} {
	if len(x) == 0 {
		return map[string]interface{}{"n": 0}
	}
	s := append([]float64(nil), x...)
	sort.Float64s(s)
	var sum float64
	below := 0
	for _, v := range x {
		sum += v
		if v < rbAllowed {
			below++
		}
	}
	return map[string]interface{}{
		"n": len(x), "mean": rbClean(sum / float64(len(x))), "p05": rbClean(rbPct(s, 5)),
		"p50": rbClean(rbPct(s, 50)), "p95": rbClean(rbPct(s, 95)),
		"below_0.4": below, "frac_below_0.4": float64(below) / float64(len(x)),
	}
}

type rbStratum struct {
	name string
	test func(f []float64) bool
}

func rbStrata() []rbStratum {
	dl := func(f []float64) float64 { return math.Expm1(f[8]) }
	return []rbStratum{
		{"all", func(f []float64) bool { return true }},
		{"tcp", func(f []float64) bool { return f[16] > 0.5 && f[15] <= 0.5 }},
		{"udp", func(f []float64) bool { return f[15] > 0.5 }},
		{"tcp_idle_lt4KiB", func(f []float64) bool { return f[16] > 0.5 && dl(f) < 4.0/1024 }},
		{"tcp_short_4_64KiB", func(f []float64) bool { return f[16] > 0.5 && dl(f) >= 4.0/1024 && dl(f) < 64.0/1024 }},
		{"tcp_mid_64KiB_1MiB", func(f []float64) bool { return f[16] > 0.5 && dl(f) >= 64.0/1024 && dl(f) < 1 }},
		{"tcp_bulk_ge_1MiB", func(f []float64) bool { return f[16] > 0.5 && dl(f) >= 1 }},
		{"high_rtt_gt140ms", func(f []float64) bool { return f[3] > math.Log1p(140) }},
		{"loss_gt0.5pct", func(f []float64) bool { return f[17] > 0.005 || f[18] > 0.005 }},
		{"has_failures", func(f []float64) bool { return f[1] > 0.5 }},
		{"cold_history", func(f []float64) bool { return f[9] == 0 && f[11] == 0 }},
		{"stale_gt1h_with_history", func(f []float64) bool { return f[14] > math.Log1p(3600) && f[11] > 0 }},
	}
}

func rbProbeRow(udp bool, success, failure, conn, rtt, upMB, dlMB, rateKB, histKB, ageS, loss float64) []float64 {
	f := make([]float64, 30)
	dur := (conn/1000 + dlMB*1024/rateKB) / 60
	f[0], f[1] = success, failure
	f[2], f[3] = math.Log1p(conn), math.Log1p(rtt)
	f[4], f[8] = math.Log1p(upMB), math.Log1p(dlMB)
	f[10], f[11] = math.Log1p(rateKB), math.Log1p(histKB)
	f[12], f[14] = math.Log1p(dur), math.Log1p(ageS)
	if udp {
		f[15] = 1
	} else {
		f[16] = 1
	}
	f[17], f[18] = loss, loss
	if upMB > dlMB {
		f[23] = dlMB / upMB
	} else {
		f[23] = -upMB / dlMB
	}
	f[24] = math.Log1p((upMB + dlMB) / dur)
	return f
}

func TestRouterBenchAgree(t *testing.T) {
	spec := os.Getenv("RB_MODELS")
	csvPath := os.Getenv("RB_CSV")
	if spec == "" || csvPath == "" {
		t.Skip("RB_MODELS / RB_CSV not set")
	}
	rows := rbLoadRows(t, csvPath, 0)
	var models []rbModel
	for _, kv := range strings.Split(spec, ",") {
		p := strings.SplitN(kv, "=", 2)
		if len(p) != 2 {
			t.Fatalf("bad RB_MODELS entry %q", kv)
		}
		tf, err := LoadTransformsFromModel(p[1])
		if err != nil {
			t.Fatalf("%s transforms: %v", p[0], err)
		}
		ens, err := leaves.LGEnsembleFromFile(p[1], false)
		if err != nil {
			t.Fatalf("%s load: %v", p[0], err)
		}
		models = append(models, rbModel{p[0], tf, ens})
	}
	score := func(m rbModel, f []float64) float64 {
		return m.ens.PredictSingle(m.tf.ApplyTransforms(append([]float64(nil), f...)), 0)
	}
	preds := make([][]float64, len(models))
	nonFinite := make([]int, len(models))
	for mi, m := range models {
		preds[mi] = make([]float64, len(rows))
		for i := range rows {
			v := score(m, rows[i].f)
			if math.IsNaN(v) || math.IsInf(v, 0) {
				nonFinite[mi]++
			}
			preds[mi][i] = v
		}
	}
	out := map[string]interface{}{"rows": len(rows), "reference": models[0].name}
	nf := map[string]int{}
	for mi, m := range models {
		nf[m.name] = nonFinite[mi]
	}
	out["non_finite"] = nf

	strata := rbStrata()
	sres := map[string]interface{}{}
	for _, s := range strata {
		var idx []int
		for i := range rows {
			if s.test(rows[i].f) {
				idx = append(idx, i)
			}
		}
		entry := map[string]interface{}{"n": len(idx)}
		per := map[string]interface{}{}
		for mi, m := range models {
			xs := make([]float64, len(idx))
			for k, i := range idx {
				xs[k] = preds[mi][i]
			}
			st := rbStats(xs)
			if mi > 0 {
				newBlocks, unblocked := 0, 0
				var maxAbs, sumAbs float64
				d := make([]float64, 0, len(idx))
				for _, i := range idx {
					a, b := preds[0][i], preds[mi][i]
					if a >= rbAllowed && b < rbAllowed {
						newBlocks++
					}
					if a < rbAllowed && b >= rbAllowed {
						unblocked++
					}
					ad := math.Abs(b - a)
					d = append(d, ad)
					sumAbs += ad
					if ad > maxAbs {
						maxAbs = ad
					}
				}
				sort.Float64s(d)
				st["new_blocks_vs_ref"] = newBlocks
				st["unblocked_vs_ref"] = unblocked
				if len(d) > 0 {
					st["abs_delta_mean"] = sumAbs / float64(len(d))
					st["abs_delta_p99"] = rbPct(d, 99)
					st["abs_delta_max"] = maxAbs
				}
			}
			per[m.name] = st
		}
		entry["models"] = per
		sres[s.name] = entry
	}
	out["strata"] = sres

	// Row-level rank agreement and node-level agreement
	rowSp := map[string]interface{}{}
	nodeSp := map[string]interface{}{}
	top1 := map[string]interface{}{}
	type key struct{ g, n string }
	sums := make([]map[key]float64, len(models))
	cnts := map[key]int{}
	live := map[key]float64{}
	for mi := range models {
		sums[mi] = map[key]float64{}
	}
	for i := range rows {
		k := key{rows[i].group, rows[i].node}
		cnts[k]++
		live[k] += rows[i].weight
		for mi := range models {
			sums[mi][k] += preds[mi][i]
		}
	}
	groups := map[string][]key{}
	for k := range cnts {
		groups[k.g] = append(groups[k.g], k)
	}
	for mi := 1; mi < len(models); mi++ {
		nm := models[mi].name
		rowSp[nm] = rbClean(rbSpearman(preds[0], preds[mi]))
		var gs []float64
		agree, total := 0, 0
		for _, ks := range groups {
			if len(ks) < 3 {
				continue
			}
			sort.Slice(ks, func(a, b int) bool {
				if ks[a].g != ks[b].g {
					return ks[a].g < ks[b].g
				}
				return ks[a].n < ks[b].n
			})
			a := make([]float64, len(ks))
			b := make([]float64, len(ks))
			for j, k := range ks {
				a[j] = sums[0][k] / float64(cnts[k])
				b[j] = sums[mi][k] / float64(cnts[k])
			}
			if sp := rbSpearman(a, b); !math.IsNaN(sp) {
				gs = append(gs, sp)
			}
			ba, bb := 0, 0
			for j := range a {
				if a[j] > a[ba] {
					ba = j
				}
				if b[j] > b[bb] {
					bb = j
				}
			}
			total++
			if ba == bb {
				agree++
			}
		}
		sort.Float64s(gs)
		nodeSp[nm] = map[string]interface{}{"groups": len(gs), "median_spearman": rbClean(rbPct(gs, 50)), "p10_spearman": rbClean(rbPct(gs, 10))}
		top1[nm] = map[string]interface{}{"groups": total, "top1_agree": agree}
	}
	out["row_spearman_vs_ref"] = rowSp
	out["node_rank_agreement_vs_ref"] = nodeSp
	out["group_top1_agreement_vs_ref"] = top1

	// Constructed probes (NOT measured traffic): known blind spots from the audit.
	type probe struct {
		name       string
		good, bad  []float64
		desc       string
	}
	probes := []probe{
		{"bulk_tcp_fast_vs_low_rtt_slow",
			rbProbeRow(false, 50, 0, 80, 90, 0.01, 2.0, 2500, 2500, 10, 0),
			rbProbeRow(false, 50, 0, 25, 25, 0.01, 2.0, 64, 64, 10, 0),
			"2 MiB: 20 Mbps/90 ms should beat 0.5 Mbps/25 ms"},
		{"cold_fresh_vs_stale_degraded",
			rbProbeRow(false, 10, 0, 30, 35, 0.01, 0.25, 1200, 0, 5, 0),
			rbProbeRow(false, 100, 0, 30, 35, 0.01, 0.25, 125, 6400, 86400, 0),
			"cold history 10 Mbps now should beat stale history now 1 Mbps"},
		{"tcp_clean_high_rtt_vs_lossy_low_rtt",
			rbProbeRow(false, 50, 0, 110, 120, 0.01, 0.5, 1500, 1500, 10, 0),
			rbProbeRow(false, 50, 0, 30, 35, 0.01, 0.5, 1500, 1500, 10, 0.03),
			"0% loss 120 ms should beat 3% loss 35 ms"},
		{"udp_clean_high_rtt_vs_lossy_low_rtt",
			rbProbeRow(true, 50, 0, 60, 120, 0.01, 0.02, 500, 500, 10, 0),
			rbProbeRow(true, 50, 0, 20, 35, 0.01, 0.02, 500, 500, 10, 0.03),
			"UDP 0% loss 120 ms should beat 3% loss 35 ms"},
		{"idle_low_rtt_vs_high_rtt",
			rbProbeRow(false, 50, 0, 20, 25, 0.0001, 0.001, 500, 5000, 10, 0),
			rbProbeRow(false, 50, 0, 95, 110, 0.0001, 0.001, 500, 5000, 10, 0),
			"<4 KiB: 25 ms should beat 110 ms"},
	}
	pres := map[string]interface{}{}
	for _, p := range probes {
		e := map[string]interface{}{"desc": p.desc}
		for _, m := range models {
			g, b := score(m, p.good), score(m, p.bad)
			e[m.name] = map[string]interface{}{"preferred": g, "disfavored": b, "margin": g - b, "correct": g > b}
		}
		pres[p.name] = e
	}
	out["constructed_probes"] = pres

	js, _ := json.MarshalIndent(out, "", " ")
	fmt.Printf("RB_AGREE_BEGIN\n%s\nRB_AGREE_END\n", js)
}
