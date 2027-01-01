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
			c.SetDeadline(time.Now().Add(4 * time.Second))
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
	cfg := fmt.Sprintf("socks-port: %d\nallow-lan: false\nlog-level: debug\nipv6: false\nlgbm-auto-update: false\nprofile: {store-selected: false}\nproxies:\n  - {name: A, type: http, server: 127.0.0.1, port: %d}\n  - {name: B, type: http, server: 127.0.0.1, port: %d}\nproxy-groups:\n  - {name: Local, type: smart, proxies: [A, B], url: 'http://127.0.0.1:%d/', interval: 600, lazy: true, uselightgbm: true, collectdata: true}\nrules:\n  - MATCH,Local\n", port(l), port(a), port(b), port(a))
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
	time.Sleep(time.Second)
}

