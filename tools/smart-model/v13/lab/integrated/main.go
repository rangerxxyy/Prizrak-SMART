package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

func check(e error) {
	if e != nil {
		panic(e)
	}
}
func listen() net.Listener    { l, e := net.Listen("tcp4", "127.0.0.1:0"); check(e); return l }
func port(l net.Listener) int { return l.Addr().(*net.TCPAddr).Port }

var phase atomic.Int32
var hits [3][2]atomic.Int32
var rejects atomic.Int32

func serve(l net.Listener, id int) {
	for {
		c, e := l.Accept()
		if e != nil {
			return
		}
		go func() {
			defer c.Close()
			c.SetDeadline(time.Now().Add(65 * time.Second))
			b := bufio.NewReader(c)
			s, e := b.ReadString('\n')
			if e != nil {
				return
			}
			for {
				line, e := b.ReadString('\n')
				if e != nil {
					return
				}
				if line == "\r\n" {
					break
				}
			}
			if !strings.HasPrefix(s, "CONNECT 192.0.2.1:443 ") {
				fmt.Fprint(c, "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
				return
			}
			p := phase.Load()
			if p == 1 && id == 0 {
				rejects.Add(1)
				fmt.Fprint(c, "HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\n\r\n")
				return
			}
			time.Sleep(time.Duration(4+id*31) * time.Millisecond)
			fmt.Fprint(c, "HTTP/1.1 200 Connection Established\r\n\r\n")
			v := make([]byte, 1024)
			if _, e := io.ReadFull(b, v); e != nil {
				return
			}
			if v[0] == 177 {
				for {
					if _, err := c.Write(v); err != nil {
						return
					}
					if _, err := io.ReadFull(b, v); err != nil {
						return
					}
				}
			}
			hits[p][id].Add(1)
			c.Write(bytes.Repeat(v, 512))
		}()
	}
}
func request(addr string, i int) bool {
	c, e := net.DialTimeout("tcp4", addr, time.Second)
	if e != nil {
		return false
	}
	defer c.Close()
	c.SetDeadline(time.Now().Add(3 * time.Second))
	c.Write([]byte{5, 1, 0})
	var resp [10]byte
	if _, e = io.ReadFull(c, resp[:2]); e != nil || resp[1] != 0 {
		return false
	}
	c.Write([]byte{5, 1, 0, 1, 192, 0, 2, 1, 1, 187})
	if _, e = io.ReadFull(c, resp[:]); e != nil || resp[1] != 0 {
		return false
	}
	v := bytes.Repeat([]byte{byte(i + 1)}, 1024)
	c.Write(v)
	z := make([]byte, 512*1024)
	_, e = io.ReadFull(c, z)
	return e == nil && bytes.Equal(z, bytes.Repeat(v, 512))
}
func main() {
	a, b := listen(), listen()
	defer a.Close()
	defer b.Close()
	go serve(a, 0)
	go serve(b, 1)
	l := listen()
	addr := l.Addr().String()
	cfg := fmt.Sprintf("socks-port: %d\nallow-lan: false\nlog-level: debug\nipv6: false\nlgbm-auto-update: false\nprofile: {store-selected: false}\nproxies:\n  - {name: A, type: http, server: 127.0.0.1, port: %d}\n  - {name: B, type: http, server: 127.0.0.1, port: %d}\nproxy-groups:\n  - {name: Local, type: smart, proxies: [A, B], url: 'http://127.0.0.1:%d/', interval: 600, lazy: true, uselightgbm: true, collectdata: true}\n  - {name: Datagram, type: smart, proxies: [DIRECT], interval: 600, lazy: true, uselightgbm: true}\nrules:\n  - NETWORK,UDP,Datagram\n  - MATCH,Local\n", port(l), port(a), port(b), port(a))
	check(os.WriteFile("config.yaml", []byte(cfg), 0600))
	l.Close()
	wd, _ := os.Getwd()
	f, e := os.Create("run.log")
	check(e)
	defer f.Close()
	cmd := exec.Command("../labcore", "-d", wd, "-f", wd+"/config.yaml")
	cmd.Stdout = f
	cmd.Stderr = f
	check(cmd.Start())
	defer func() {
		cmd.Process.Signal(syscall.SIGTERM)
		tm := time.AfterFunc(5*time.Second, func() { cmd.Process.Kill() })
		cmd.Wait()
		if cmd.ProcessState != nil {
			r := cmd.ProcessState.SysUsage().(*syscall.Rusage)
			fmt.Printf("{\"cpu_ms\":%d,\"maxrss\":%d}\n", (r.Utime.Nano()+r.Stime.Nano())/1000000, r.Maxrss)
		}
		tm.Stop()
	}()
	for j := 0; j < 300; j++ {
		c, e := net.DialTimeout("tcp4", addr, 20*time.Millisecond)
		if e == nil {
			c.Close()
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	time.Sleep(500 * time.Millisecond)
	datagrams(addr)

	for p := 0; p < 3; p++ {
		phase.Store(int32(p))
		var times []int64
		fail := 0
		for i := 0; i < 30; i++ {
			t := time.Now()
			if request(addr, i) {
				times = append(times, time.Since(t).Microseconds())
			} else {
				fail++
			}
			time.Sleep(60 * time.Millisecond)
		}
		json.NewEncoder(os.Stdout).Encode(map[string]any{"phase": p, "us": times, "failed": fail, "A": hits[p][0].Load(), "B": hits[p][1].Load(), "rejects_total": rejects.Load()})
	}
	durationTest(addr)
}

func durationTest(addr string) {
	c, err := net.DialTimeout("tcp4", addr, time.Second)
	check(err)
	defer c.Close()
	c.SetDeadline(time.Now().Add(60 * time.Second))
	c.Write([]byte{5, 1, 0})
	var msg [10]byte
	_, err = io.ReadFull(c, msg[:2])
	check(err)
	c.Write([]byte{5, 1, 0, 1, 192, 0, 2, 1, 1, 187})
	_, err = io.ReadFull(c, msg[:])
	check(err)
	b := bytes.Repeat([]byte{177}, 1024)
	start := time.Now()
	for i := 0; i < 60; i++ {
		_, err = c.Write(b)
		check(err)
		_, err = io.ReadFull(c, b)
		check(err)
		if b[0] != 177 {
			panic("bad stream")
		}
		time.Sleep(500 * time.Millisecond)
	}
	fmt.Printf("{\"stream_ms\":%d}\n", time.Since(start).Milliseconds())
}
func datagrams(addr string) {
	echo, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	check(err)
	defer echo.Close()
	go func() {
		b := make([]byte, 1024)
		for {
			n, from, e := echo.ReadFromUDP(b)
			if e != nil {
				return
			}
			if n > 0 && b[0]%10 != 0 {
				echo.WriteToUDP(b[:n], from)
			}
		}
	}()
	c, err := net.DialTimeout("tcp4", addr, time.Second)
	check(err)
	defer c.Close()
	c.SetDeadline(time.Now().Add(3 * time.Second))
	c.Write([]byte{5, 1, 0})
	var msg [10]byte
	_, err = io.ReadFull(c, msg[:2])
	check(err)
	c.Write([]byte{5, 3, 0, 1, 0, 0, 0, 0, 0, 0})
	_, err = io.ReadFull(c, msg[:])
	check(err)
	relay, err := net.ResolveUDPAddr("udp4", addr)
	check(err)
	u, err := net.DialUDP("udp4", nil, relay)
	check(err)
	defer u.Close()
	port := echo.LocalAddr().(*net.UDPAddr).Port
	var ok, dropped int
	for j := 0; j < 100; j++ {
		u.SetDeadline(time.Now().Add(150 * time.Millisecond))
		_, err = u.Write([]byte{0, 0, 0, 1, 127, 0, 0, 1, byte(port >> 8), byte(port), byte(j), 1, 2, 3})
		check(err)
		var resp [128]byte
		n, e := u.Read(resp[:])
		if e != nil {
			if j%10 == 0 {
				dropped++
			}
			continue
		}
		if n == 14 && resp[10] == byte(j) {
			ok++
		}
	}
	fmt.Printf("{\"udp_ok\":%d,\"expected_loss\":%d}\n", ok, dropped)
}
