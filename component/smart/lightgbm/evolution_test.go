package lightgbm

import (
	"fmt"
	"io"
	"math/rand"
	"net"
	"os"
	"runtime"
	"runtime/metrics"
	"sync"
	"testing"
	"time"
)

func cpuSeconds() float64 {
	v := []metrics.Sample{{Name: "/cpu/classes/total:cpu-seconds"}, {Name: "/cpu/classes/idle:cpu-seconds"}}
	metrics.Read(v)
	return v[0].Value.Float64() - v[1].Value.Float64()
}

type profile struct {
	name                             string
	size, flows, delay, jitter, drop int
	rate                             float64
}

func TestPhysical(t *testing.T) {
	if os.Getenv("EV_PHYS") == "" {
		t.Skip()
	}
	ps := []profile{}
	for _, r := range []float64{.1, .25, .5, 1, 2, 5, 10, 50, 100} {
		for _, s := range []string{"fixed", "adaptive"} {
			n := 4096
			if s == "adaptive" {
				n = int(r * 12000)
				if n < 1024 {
					n = 1024
				}
				if n > 262144 {
					n = 262144
				}
			}
			ps = append(ps, profile{fmt.Sprintf("%s%g", s, r), n, 1, 0, 0, 0, r})
		}
	}
	ps = append(ps, profile{"multi", 131072, 4, 0, 0, 0, 0}, profile{"long", 1048576, 1, 0, 0, 0, 0}, profile{"pause", 65536, 1, 35, 0, 0, 0}, profile{"recover", 65536, 1, 0, 0, 0, 0}, profile{"udpClean", 64, 1, 0, 0, 0, 0}, profile{"udpDelay", 64, 1, 2, 1, 0, 0}, profile{"udpDrop", 64, 1, 1, 1, 5, 0}, profile{"udpJitter", 64, 1, 1, 3, 2, 0})
	if os.Getenv("EV_BULK") != "" {
		ps = nil
		for _, r := range []float64{1, 2, 5, 10, 50, 100} {
			ps = append(ps, profile{fmt.Sprintf("bulk%g", r), 98304, 1, 0, 0, 0, r})
		}
		for _, n := range []string{"slowup", "slowdown"} {
			ps = append(ps, profile{n, 98304, 1, 0, 0, 0, 3})
		}
	}
	if os.Getenv("EV_BLIND") != "" {
		ps = nil
		for _, r := range []float64{2, 4, 8, 16, 32, 64, 100} {
			ps = append(ps, profile{fmt.Sprintf("blind%g", r), 131072, 1, 0, 0, 0, r})
		}
	}
	fmt.Println("profile,rep,proto,bytes,flows,cap_mbps,delay_ms,jitter_ms,drop_pct,unloaded_us,loaded_us,up_us,down_us,miss")
	for rep := 0; rep < 30; rep++ {
		for j, p := range ps {
			rng := rand.New(rand.NewSource(int64(8000 + rep*100 + j)))
			if p.size == 64 {
				c, e := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
				if e != nil {
					t.Fatal(e)
				}
				a, e := net.DialUDP("udp4", nil, c.LocalAddr().(*net.UDPAddr))
				if e != nil {
					t.Fatal(e)
				}
				var buf [64]byte
				miss := 0
				start := time.Now()
				for i := 0; i < 32; i++ {
					c.SetDeadline(time.Now().Add(time.Second))
					a.SetDeadline(time.Now().Add(time.Second))
					if _, e = a.Write(buf[:]); e != nil {
						t.Fatal(e)
					}
					_, from, e := c.ReadFromUDP(buf[:])
					if e != nil {
						t.Fatal(e)
					}
					if rng.Intn(100) < p.drop {
						miss++
						continue
					}
					time.Sleep(time.Duration(p.delay+rng.Intn(p.jitter+1)) * time.Millisecond)
					if _, e = c.WriteToUDP(buf[:], from); e != nil {
						t.Fatal(e)
					}
					if _, e = a.Read(buf[:]); e != nil {
						t.Fatal(e)
					}
				}
				fmt.Printf("%s,%d,udp,64,1,0,%d,%d,%d,,%d,,,%d\n", p.name, rep, p.delay, p.jitter, p.drop, time.Since(start).Microseconds()/int64(32-miss), miss)
				a.Close()
				c.Close()
				continue
			}
			l, e := net.Listen("tcp4", "127.0.0.1:0")
			if e != nil {
				t.Fatal(e)
			}
			pairs := make([][2]net.Conn, p.flows+1)
			for i := range pairs {
				a, e := net.DialTimeout("tcp4", l.Addr().String(), time.Second)
				if e != nil {
					t.Fatal(e)
				}
				b, e := l.Accept()
				if e != nil {
					t.Fatal(e)
				}
				a.SetDeadline(time.Now().Add(4 * time.Second))
				b.SetDeadline(time.Now().Add(4 * time.Second))
				pairs[i] = [2]net.Conn{a, b}
			}
			l.Close()
			ping := func() int64 {
				start := time.Now()
				for i := 0; i < 5; i++ {
					for k := 0; k < 2; k++ {
						if _, e := pairs[0][k].Write([]byte{1}); e != nil {
							t.Fatal(e)
						}
						if _, e := io.ReadFull(pairs[0][1-k], make([]byte, 1)); e != nil {
							t.Fatal(e)
						}
					}
				}
				return time.Since(start).Microseconds() / 5
			}
			unloaded := ping()
			loaded := int64(0)
			transfer := func(k int) int64 {
				start := time.Now()
				var wg sync.WaitGroup
				wg.Add(2 * p.flows)
				for _, pair := range pairs[1:] {
					go func(c net.Conn) {
						defer wg.Done()
						buf := make([]byte, p.size)
						for i := 0; i < 8; i++ {
							if p.rate > 0 && !(p.name == "slowup" && k == 1 || p.name == "slowdown" && k == 0) {
								time.Sleep(time.Until(start.Add(time.Duration(float64(p.size*(i+1)) * 1e3 / p.rate))))
							}
							if i == 2 && p.delay > 0 {
								time.Sleep(time.Duration(p.delay) * time.Millisecond)
							}
							if _, e := c.Write(buf[i*p.size/8 : (i+1)*p.size/8]); e != nil {
								t.Error(e)
								return
							}
						}
					}(pair[k])
					go func(c net.Conn) {
						defer wg.Done()
						if _, e := io.CopyN(io.Discard, c, int64(p.size)); e != nil {
							t.Error(e)
						}
					}(pair[1-k])
				}
				runtime.Gosched()
				loaded += ping()
				wg.Wait()
				return time.Since(start).Microseconds()
			}
			up := transfer(0)
			down := transfer(1)
			for _, pair := range pairs {
				pair[0].Close()
				pair[1].Close()
			}
			fmt.Printf("%s,%d,tcp,%d,%d,%g,%d,0,0,%d,%d,%d,%d,0\n", p.name, rep, p.size, p.flows, p.rate, p.delay, unloaded, loaded/2, up, down)
		}
	}
}

// TestQueue uses actual UDP datagrams. The bottleneck is a userspace FIFO,
// not a kernel qdisc or a measurement of the subscriber's WAN.
func TestQueue(t *testing.T) {
	if os.Getenv("EV_FIFO") == "" {
		t.Skip()
	}
	fmt.Println("profile,rep,proto,bytes,flows,cap_mbps,delay_ms,jitter_ms,drop_pct,unloaded_us,loaded_us,up_us,down_us,miss")
	for rep := 0; rep < 30; rep++ {
		id := 0
		for _, delay := range []int{1, 5, 20} {
			for _, jitter := range []int{0, 3} {
				for _, loss := range []int{0, 5} {
					for _, rate := range []int{5, 20} {
						id++
						rng := rand.New(rand.NewSource(int64(1901 + rep*100 + id)))
						srv, e := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
						if e != nil {
							t.Fatal(e)
						}
						cli, e := net.DialUDP("udp4", nil, srv.LocalAddr().(*net.UDPAddr))
						if e != nil {
							srv.Close()
							t.Fatal(e)
						}
						srv.SetDeadline(time.Now().Add(time.Second))
						cli.SetDeadline(time.Now().Add(time.Second))
						miss := 0
						probe := func(count int) int64 {
							start := time.Now()
							var data [1000]byte
							for i := 0; i <= count; i++ {
								if _, e := cli.Write(data[:]); e != nil {
									t.Fatal(e)
								}
							}
							// Serialize a burst before its trailing probe. Only background data are dropped.
							for i := 0; i <= count; i++ {
								n, from, e := srv.ReadFromUDP(data[:])
								if e != nil {
									t.Fatal(e)
								}
								if i < count && rng.Intn(100) < loss {
									miss++
									continue
								}
								due := start.Add(time.Duration((i+1-miss)*n*8/rate) * time.Microsecond)
								time.Sleep(time.Until(due))
								if i == count {
									time.Sleep(time.Duration(delay+rng.Intn(jitter+1)) * time.Millisecond)
									if _, e = srv.WriteToUDP(data[:64], from); e != nil {
										t.Fatal(e)
									}
								}
							}
							if _, e := cli.Read(data[:]); e != nil {
								t.Fatal(e)
							}
							return time.Since(start).Microseconds()
						}
						unloaded := probe(0)
						loaded := probe(20)
						cli.Close()
						srv.Close()
						fmt.Printf("fifo%d,%d,udp,1000,1,%d,%d,%d,%d,%d,%d,,,%d\n", id, rep, rate, delay, jitter, loss, unloaded, loaded, miss)
					}
				}
			}
		}
	}
}
