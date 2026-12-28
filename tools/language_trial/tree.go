// The same as tree.cpp, line by line.
package main

import "C"
import (
	"math"
	"unsafe"
)

const leaf, extra = 16, 2

type point struct {
	x  [3]float64
	id int64
}
type near struct {
	d2 float64
	p  point
}
type node struct {
	low, high            float64
	dim, right, from, to int32
}
type anchor struct {
	q     [3]float64
	reach float64
	n     int
}
type best struct {
	near     []near
	k, found int
	r2       float64
}
type tree struct {
	nodes   []node
	pts     []point
	lo, hi  [3]float64
	anchors []anchor
	kept    []point
	m, k    int
	ub      float64
}

func dist2(a, b *[3]float64) float64 {
	x, y, z := a[0]-b[0], a[1]-b[1], a[2]-b[2]
	return x*x + y*y + z*z
}
func (b *best) put(d2 float64, p *point) {
	k := b.k
	a := k - 1
	if b.found < k {
		a = b.found
		b.found++
	}
	n := b.near[:k]
	for ; a > 0 && (n[a-1].d2 > d2 || (n[a-1].d2 == d2 && n[a-1].p.id > p.id)); a-- {
		n[a] = n[a-1]
	}
	n[a] = near{d2, *p}
	if b.found == k {
		b.r2 = n[k-1].d2
	}
}
func (b *best) scan(pts []point, q *[3]float64) {
	for i := range pts {
		p := &pts[i]
		d2 := dist2(&p.x, q)
		if d2 < b.r2 || (b.found == b.k && d2 == b.r2 && p.id < b.near[b.k-1].p.id) {
			b.put(d2, p)
		}
	}
}
func bounds(pts []point) (l, h [3]float64) {
	l, h = pts[0].x, pts[0].x
	for i := range pts {
		for d, v := range pts[i].x {
			if v < l[d] {
				l[d] = v
			}
			if v > h[d] {
				h[d] = v
			}
		}
	}
	return
}
func choose(p []point, m, d int) { // Hoare's selection: p[m] in its place, no larger before it, no smaller after it
	a, b := 0, len(p)-1
	for a < b {
		x, y, z := p[a].x[d], p[(a+b)/2].x[d], p[b].x[d]
		v := math.Max(math.Min(x, y), math.Min(math.Max(x, y), z))
		i, j := a, b
		for i <= j {
			for p[i].x[d] < v {
				i++
			}
			for p[j].x[d] > v {
				j--
			}
			if i <= j {
				p[i], p[j] = p[j], p[i]
				i++
				j--
			}
		}
		if m <= j {
			b = j
		} else if m >= i {
			a = i
		} else {
			return
		}
	}
}
func (t *tree) make(a, b int) int32 {
	me := len(t.nodes)
	t.nodes = append(t.nodes, node{0, 0, -1, 0, int32(a), int32(b)})
	if b-a <= leaf {
		return int32(me)
	}
	l, h := bounds(t.pts[a:b])
	d := 0
	for e := 1; e < 3; e++ {
		if h[e]-l[e] > h[d]-l[d] {
			d = e
		}
	}
	if !(h[d] > l[d]) {
		return int32(me)
	}
	m := a + (b-a)/2
	choose(t.pts[a:b], m-a, d)
	low := t.pts[a].x[d]
	for i := a; i < m; i++ {
		if v := t.pts[i].x[d]; v > low {
			low = v
		}
	}
	t.nodes[me].dim, t.nodes[me].low, t.nodes[me].high = int32(d), low, t.pts[m].x[d]
	t.make(a, m)
	r := t.make(m, b)
	t.nodes[me].right = r
	return int32(me)
}
func (t *tree) down(v int32, s, q *[3]float64, b *best) {
	c := &t.nodes[v]
	if c.dim < 0 {
		b.scan(t.pts[c.from:c.to], q)
		return
	}
	d := c.dim
	x := q[d]
	first, second, g := c.right, v+1, x-c.low
	if x-c.low < c.high-x {
		first, second, g = v+1, c.right, c.high-x
	}
	if g > 0 {
		g *= g
	} else {
		g = 0
	}
	t.down(first, s, q, b)
	was := s[d]
	if g > was {
		s[d] = g
	}
	if s[0]+s[1]+s[2] <= b.r2 {
		t.down(second, s, q, b)
	}
	s[d] = was
}
func (t *tree) nearest(q *[3]float64, k int, ub float64, nr []near) int {
	b := best{nr, k, 0, ub * ub}
	if len(t.pts) == 0 {
		return 0
	}
	var s [3]float64
	for d := range s {
		g := t.lo[d] - q[d]
		if h := q[d] - t.hi[d]; h > g {
			g = h
		}
		if g > 0 {
			s[d] = g * g
		}
	}
	if s[0]+s[1]+s[2] <= b.r2 {
		t.down(0, &s, q, &b)
	}
	return b.found
}
func (t *tree) nearestKept(i int, q *[3]float64, k int, ub float64, nr, wide []near) int {
	kk := k + extra
	c := t.kept[i*kk : (i+1)*kk]
	a := &t.anchors[i]
	moved := math.Sqrt(dist2(q, &a.q))
	for fresh := false; ; fresh = true {
		b := best{nr, k, 0, ub * ub}
		b.scan(c[:a.n], q)
		if fresh || math.Sqrt(b.r2)+moved < a.reach*(1-1e-12) {
			return b.found
		}
		a.reach = 1.1 * ub
		a.n = t.nearest(q, kk, a.reach, wide)
		if a.n == kk {
			a.reach = math.Sqrt(wide[kk-1].d2)
		}
		a.q = *q
		for j := 0; j < a.n; j++ {
			c[j] = wide[j].p
		}
	}
}

var trees = map[int64]*tree{}
var next int64

//export tree_make
func tree_make(x *float64, n int64) int64 {
	X := unsafe.Slice(x, 3*n)
	t := &tree{pts: make([]point, n), nodes: make([]node, 0, 4*n/leaf+1), m: -1}
	for i := range t.pts {
		t.pts[i] = point{[3]float64{X[3*i], X[3*i+1], X[3*i+2]}, int64(i)}
	}
	if n > 0 {
		t.lo, t.hi = bounds(t.pts)
		t.make(0, int(n))
	}
	next++
	trees[next] = t
	return next
}

//export tree_query
func tree_query(h int64, q *float64, m int64, k int32, ub float64, d *float64, j *int64) {
	t, M, K := trees[h], int(m), int(k)
	kk := K + extra
	Q, D, J := unsafe.Slice(q, 3*M), unsafe.Slice(d, M*K), unsafe.Slice(j, M*K)
	nr, wide := make([]near, K), make([]near, kk)
	same := t.m == M && t.k == K && t.ub == ub && M*kk <= 1<<20
	if !same {
		t.m, t.k, t.ub, t.anchors = M, K, ub, nil
	} else if t.anchors == nil {
		t.anchors, t.kept = make([]anchor, M), make([]point, M*kk)
		for i := range t.anchors {
			t.anchors[i].reach = -1
		}
	}
	n := int64(len(t.pts))
	for i := 0; i < M; i++ {
		p := [3]float64{Q[3*i], Q[3*i+1], Q[3*i+2]}
		var f int
		if same {
			f = t.nearestKept(i, &p, K, ub, nr, wide)
		} else {
			f = t.nearest(&p, K, ub, nr)
		}
		for c := 0; c < K; c++ {
			if c < f {
				D[i*K+c], J[i*K+c] = math.Sqrt(nr[c].d2), nr[c].p.id
			} else {
				D[i*K+c], J[i*K+c] = math.Inf(1), n
			}
		}
	}
}

//export tree_free
func tree_free(h int64) { delete(trees, h) }
func main()             {}
