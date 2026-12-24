// bal_blocks and Hamming distances in Go. The algorithm, step for step, is the one in trial.c, trial.cpp and trial.rs.
// A pointer to an array of fixed size, moved along by hand, takes a constant index without a bounds check.
package main

import "C"
import (
	"math/bits"
	"unsafe"
)

func main() {}

//export nothing
func nothing(m int64, T, X, c, z, r, Jc, Jp *float64) {}

func at(p *float64, k int64) unsafe.Pointer {
	return unsafe.Pointer(uintptr(unsafe.Pointer(p)) + uintptr(k)*8)
}

// T (m, 4, 4), X (m, 3), c (m, 3), z (m, 2) -> r (m, 2), Jc (m, 2, 9), Jp (m, 2, 3)
//export bal_blocks
func bal_blocks(m int64, T_, X_, c_, z_, r_, Jc_, Jp_ *float64) {
	for k := int64(0); k < m; k++ {
		T, X, c, z := (*[16]float64)(at(T_, 16*k)), (*[3]float64)(at(X_, 3*k)), (*[3]float64)(at(c_, 3*k)), (*[2]float64)(at(z_, 2*k))
		r, Jc, Jp := (*[2]float64)(at(r_, 2*k)), (*[2][9]float64)(at(Jc_, 18*k)), (*[2][3]float64)(at(Jp_, 6*k))
		x, y, w, f, k1, k2 := X[0], X[1], X[2], c[0], c[1], c[2]
		t00, t01, t02, t10, t11, t12, t20, t21, t22 := T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]
		Px, Py, Pz := t00*x+t01*y+t02*w+T[3], t10*x+t11*y+t12*w+T[7], t20*x+t21*y+t22*w+T[11]
		iz := 1 / Pz
		p0, p1 := -Px*iz, -Py*iz
		r2 := p0*p0 + p1*p1
		rad, g := 1+k1*r2+k2*r2*r2, 2*(k1+2*k2*r2)
		off := f * (g * p0 * p1)
		p, d := [2]float64{p0, p1}, [2][2]float64{{f * (rad + g*p0*p0), off}, {off, f * (rad + g*p1*p1)}}
		for i := range d {
			a0, a1, a2 := -d[i][0]*iz, -d[i][1]*iz, -(d[i][0]*p0+d[i][1]*p1)*iz
			b0, b1, b2 := a0*t00+a1*t10+a2*t20, a0*t01+a1*t11+a2*t21, a0*t02+a1*t12+a2*t22
			J, B := &Jc[i], &Jp[i]
			r[i] = f*rad*p[i] - z[i]
			B[0], B[1], B[2], J[0], J[1], J[2] = b0, b1, b2, b0, b1, b2
			J[3], J[4], J[5] = b2*y-b1*w, b0*w-b2*x, b1*x-b0*y
			J[6], J[7], J[8] = rad*p[i], f*r2*p[i], f*r2*r2*p[i]
		}
	}
}

// a (n, 32), b (m, 32) -> out (n, m)
//export hamming
func hamming(n, m int64, a, b *uint8, out *int32) {
	o := uintptr(unsafe.Pointer(out))
	for i := int64(0); i < n; i++ {
		x := (*[4]uint64)(unsafe.Pointer(uintptr(unsafe.Pointer(a)) + uintptr(32*i)))
		x0, x1, x2, x3 := x[0], x[1], x[2], x[3]
		for j := int64(0); j < m; j++ {
			y := (*[4]uint64)(unsafe.Pointer(uintptr(unsafe.Pointer(b)) + uintptr(32*j)))
			s := bits.OnesCount64(x0^y[0]) + bits.OnesCount64(x1^y[1]) + bits.OnesCount64(x2^y[2]) + bits.OnesCount64(x3^y[3])
			*(*int32)(unsafe.Pointer(o)) = int32(s)
			o += 4
		}
	}
}
