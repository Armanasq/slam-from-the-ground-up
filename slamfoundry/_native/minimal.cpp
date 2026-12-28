// Essential matrices through five matches, sample by sample: the twin of the NumPy code in slamfoundry.minimal.five_point, with the same equations
// and the same acceptance. The steps are the textbook ones: Householder QR for the null space, Gaussian elimination with partial pivots, Francis'
// double-shift QR for the eigenvalues (Golub and Van Loan, sec. 7.5). An eigenvector comes from the eigenvalue and six of the equations.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Reals = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
constexpr int EIG = 10;
// The eigenvalue loop writes along columns what it reads along rows a moment later. With vector loads that waits for the store: 15 % slower.
#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR __attribute__((optimize("no-tree-vectorize")))
#else
#define SCALAR
#endif

// Monomials as in slamfoundry.minimal: ten quadratic ones in the order (i <= j), and the cubic ones with 1, x, y, z powers sorted so that the last ten
// carry a factor w. PUT[m][k]: the cubic monomial that quadratic m times variable k is. FACTOR: the three variables of each cubic one.
struct Tables {
    int two[10][2], three[20][3], put[10][4];
    Tables() {
        int n = 0;
        for (int i = 0; i < 4; i++) for (int j = i; j < 4; j++) { two[n][0] = i; two[n++][1] = j; }
        n = 0;
        for (int w = 0; w < 4; w++)
            for (int i = 0; i < 4; i++) for (int j = i; j < 4; j++) for (int k = j; k < 4; k++)
                if ((i == 3) + (j == 3) + (k == 3) == w) { three[n][0] = i; three[n][1] = j; three[n++][2] = k; }
        for (int m = 0; m < 10; m++) for (int k = 0; k < 4; k++) {
            int t[3] = {two[m][0], two[m][1], k};
            std::sort(t, t + 3);
            for (int c = 0; c < 20; c++) if (std::equal(t, t + 3, three[c])) put[m][k] = c;
        }
    }
};
const Tables T;

// The four orthonormal vectors N[k] across the five rows of A. False if the rows depend on each other.
bool null_space(double A[5][9], double N[4][9]) {
    double beta[5];
    for (int k = 0; k < 5; k++) {
        double s = 0;
        for (int i = k; i < 9; i++) s += A[k][i] * A[k][i];
        double a = std::sqrt(s);
        if (A[k][k] > 0) a = -a;
        double v0 = A[k][k] - a, d = s - A[k][k] * a;                       // v = x - a e, |v|^2 / 2 = d
        if (!(s > 1e-24)) return false;
        beta[k] = 1 / d;
        A[k][k] = v0;
        for (int r = k + 1; r < 5; r++) {
            double p = 0;
            for (int i = k; i < 9; i++) p += A[k][i] * A[r][i];
            p *= beta[k];
            for (int i = k; i < 9; i++) A[r][i] -= p * A[k][i];
        }
    }
    for (int n = 0; n < 4; n++) {
        double *q = N[n];
        for (int i = 0; i < 9; i++) q[i] = i == 5 + n;
        for (int k = 4; k >= 0; k--) {
            double p = 0;
            for (int i = k; i < 9; i++) p += A[k][i] * q[i];
            p *= beta[k];
            for (int i = k; i < 9; i++) q[i] -= p * A[k][i];
        }
    }
    return true;
}

// The ten cubics E E^T E - tr(E E^T) E / 2 = 0 and det E = 0 for E = sum c_k N[k].
void cubics(const double N[4][9], double C[10][20]) {
    for (int r = 0; r < 10; r++) for (int c = 0; c < 20; c++) C[r][c] = 0;
    for (int m = 0; m < 10; m++) {
        const double *p = N[T.two[m][0]], *q = N[T.two[m][1]];
        double Q[9], K[3], f = T.two[m][0] == T.two[m][1] ? 0.5 : 1;         // the square terms come once
        for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++) {
            double s = 0;
            for (int c = 0; c < 3; c++) s += p[3*a+c] * q[3*b+c] + q[3*a+c] * p[3*b+c];
            Q[3*a+b] = Q[3*b+a] = f * s;
        }
        double h = 0.5 * (Q[0] + Q[4] + Q[8]);
        Q[0] -= h; Q[4] -= h; Q[8] -= h;
        for (int c = 0; c < 3; c++) {
            int d = (c + 1) % 3, e = (c + 2) % 3;
            K[c] = f * (p[d] * q[3+e] - p[e] * q[3+d] + q[d] * p[3+e] - q[e] * p[3+d]);
        }
        for (int k = 0; k < 4; k++) {
            const double *n = N[k];
            int at = T.put[m][k];
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) C[3*a+b][at] += Q[3*a] * n[b] + Q[3*a+1] * n[3+b] + Q[3*a+2] * n[6+b];
            C[9][at] += K[0] * n[6] + K[1] * n[7] + K[2] * n[8];
        }
    }
}

// B = C[:, :10]^-1 C[:, 10:]. False if a pivot is zero.
bool eliminate(const double C[10][20], double B[10][10]) {
    double A[10][20];
    std::copy(&C[0][0], &C[0][0] + 200, &A[0][0]);
    for (int k = 0; k < 10; k++) {
        int p = k;
        for (int r = k + 1; r < 10; r++) if (std::fabs(A[r][k]) > std::fabs(A[p][k])) p = r;
        if (!(std::fabs(A[p][k]) > 0)) return false;
        if (p != k) for (int c = k; c < 20; c++) std::swap(A[p][c], A[k][c]);
        double v = 1 / A[k][k];
        for (int r = k + 1; r < 10; r++) {
            double f = A[r][k] * v;
            for (int c = k + 1; c < 20; c++) A[r][c] -= f * A[k][c];
        }
    }
    for (int k = 9; k >= 0; k--) {
        for (int r = k + 1; r < 10; r++) for (int c = 0; c < 10; c++) A[k][10+c] -= A[k][r] * B[r][c];
        for (int c = 0; c < 10; c++) B[k][c] = A[k][10+c] / A[k][k];
    }
    return true;
}

// H <- P H P for P = I - beta v v^T with v of N entries from row `at` on, in rows r0 to r1 and columns c0 to c1.
template <int N>
SCALAR inline void reflect(double H[EIG][EIG], const double *v, double beta, int at, int c0, int c1, int r0, int r1) {
    double *a = H[at], *b = H[at+1], *c = H[at+N-1];
    const double v0 = v[0], v1 = v[1], v2 = N == 3 ? v[2] : 0, b0 = beta * v0, b1 = beta * v1, b2 = beta * v2;
    for (int k = c0; k <= c1; k++) {
        double s = v0 * a[k] + v1 * b[k] + (N == 3 ? v2 * c[k] : 0);
        a[k] -= b0 * s;
        b[k] -= b1 * s;
        if (N == 3) c[k] -= b2 * s;
    }
    for (int r = r0; r <= r1; r++) {
        double *h = H[r] + at, s = v0 * h[0] + v1 * h[1] + (N == 3 ? v2 * h[2] : 0);
        h[0] -= b0 * s;
        h[1] -= b1 * s;
        if (N == 3) h[2] -= b2 * s;
    }
}

// v and beta such that (I - beta v v^T) x is along the first axis. Returns the new first entry.
inline double reflector(const double *x, int n, double *v, double &beta) {
    double s = 0;
    for (int i = 0; i < n; i++) { v[i] = x[i]; s += x[i] * x[i]; }
    double a = x[0] > 0 ? -std::sqrt(s) : std::sqrt(s), d = s - x[0] * a;
    v[0] = x[0] - a;
    beta = d > 0 ? 1 / d : 0;
    return a;
}

// Eigenvalues of H, which is destroyed. Returns how many of the wanted ones it wrote to lam: the real ones, and the real part of a pair whose
// imaginary part is at most 1e-4 (1 + |lambda|), which may be a double root.
SCALAR int eigenvalues(double H[EIG][EIG], double *lam) {
    double v[3], x[3], beta;
    for (int k = 1; k < EIG - 1; k++) {                                        // to Hessenberg form by elimination, half the work of reflections
        int p = k;
        for (int i = k + 1; i < EIG; i++) if (std::fabs(H[i][k-1]) > std::fabs(H[p][k-1])) p = i;
        if (H[p][k-1] == 0) continue;
        if (p != k) {
            for (int c = k - 1; c < EIG; c++) std::swap(H[p][c], H[k][c]);
            for (int q = 0; q < EIG; q++) std::swap(H[q][p], H[q][k]);
        }
        double f[EIG], d = 1 / H[k][k-1];
        for (int i = k + 1; i < EIG; i++) {
            f[i] = H[i][k-1] * d;
            H[i][k-1] = 0;
            if (f[i] != 0) for (int c = k; c < EIG; c++) H[i][c] -= f[i] * H[k][c];
        }
        for (int q = 0; q < EIG; q++) for (int i = k + 1; i < EIG; i++) H[q][k] += f[i] * H[q][i];
    }
    int hi = EIG - 1, n = 0;
    for (int it = 0, total = 0; hi >= 0 && total < 40 * EIG; it++, total++) {
        int lo = hi;
        for (; lo > 0; lo--) {
            double s = std::fabs(H[lo-1][lo-1]) + std::fabs(H[lo][lo]);
            if (std::fabs(H[lo][lo-1]) <= 1e-13 * s) { H[lo][lo-1] = 0; break; }
        }
        if (lo == hi) { lam[n++] = H[hi][hi]; hi--; it = -1; continue; }
        double a = H[hi-1][hi-1], b = H[hi-1][hi], c = H[hi][hi-1], d = H[hi][hi];
        if (lo == hi - 1) {
            double h = 0.5 * (a - d), q = h * h + b * c, m = 0.5 * (a + d);
            if (q >= 0) {
                double z = h + (h < 0 ? -std::sqrt(q) : std::sqrt(q));        // the other root from the product, without cancellation
                lam[n++] = d + z;
                lam[n++] = z != 0 ? d - b * c / z : d;
            } else if (std::sqrt(-q) <= 1e-4 * (1 + std::sqrt(m * m - q))) lam[n++] = m;
            hi -= 2; it = -1;
            continue;
        }
        double s = a + d, t = a * d - b * c;
        if (it % 10 == 9) { double w = std::fabs(c) + std::fabs(H[hi-1][hi-2]); s = 1.5 * w; t = w * w; }   // a shift out of the blue ends a cycle
        x[0] = H[lo][lo] * (H[lo][lo] - s) + H[lo][lo+1] * H[lo+1][lo] + t;
        x[1] = H[lo+1][lo] * (H[lo][lo] + H[lo+1][lo+1] - s);
        x[2] = H[lo+1][lo] * H[lo+2][lo+1];
        for (int k = lo; k < hi; k++) {
            int m = std::min(3, hi - k + 1);
            if (k > lo) for (int i = 0; i < m; i++) x[i] = H[k+i][k-1];
            double e = reflector(x, m, v, beta);
            int end = std::min(hi, k + 3);                                    // eigenvalues only: nothing outside lo .. hi is needed
            if (m == 3) reflect<3>(H, v, beta, k, k, hi, lo, end); else reflect<2>(H, v, beta, k, k, hi, lo, end);
            if (k > lo) { H[k][k-1] = e; for (int i = 1; i < m; i++) H[k+i][k-1] = 0; }
        }
    }
    return n;
}

// (x, y, z, 1) up to scale for one x: with x known, the six equations for x times a quadratic monomial are linear in y^2, yz, z^2, y, z, 1.
// The first three are eliminated; what is left has rank two, and (y, z, 1) is the longest cross product of two of its rows.
void unknowns(const double B[10][10], double x, double c[4]) {
    double A[6][6];
    for (int r = 0; r < 6; r++) {
        const double *b = B[r];                                             // the cubics in terms of -(x^2, xy, xz, y^2, yz, z^2, x, y, z, 1)
        A[r][0] = b[3]; A[r][1] = b[4]; A[r][2] = b[5];
        A[r][3] = b[7] + x * b[1]; A[r][4] = b[8] + x * b[2]; A[r][5] = b[9] + x * (b[6] + x * b[0]);
    }
    A[0][5] += x * x * x; A[1][3] += x * x; A[2][4] += x * x; A[3][0] += x; A[4][1] += x; A[5][2] += x;
    for (int k = 0; k < 3; k++) {
        int p = k;
        for (int r = k + 1; r < 6; r++) if (std::fabs(A[r][k]) > std::fabs(A[p][k])) p = r;
        for (int s = k; s < 6; s++) std::swap(A[p][s], A[k][s]);
        double v = A[k][k] != 0 ? 1 / A[k][k] : 0;
        for (int r = k + 1; r < 6; r++) {
            double f = A[r][k] * v;
            for (int s = k + 1; s < 6; s++) A[r][s] -= f * A[k][s];
        }
    }
    double top = -1, w[3] = {0, 0, 1};
    for (int i = 3; i < 5; i++) for (int j = i + 1; j < 6; j++) {
        const double *p = A[i] + 3, *q = A[j] + 3;
        double u[3] = {p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]};
        double n = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        if (n > top) { top = n; for (int e = 0; e < 3; e++) w[e] = u[e]; }
    }
    c[0] = x * w[2]; c[1] = w[0]; c[2] = w[1]; c[3] = w[2];
}

// Gauss-Newton on the ten cubics over the unit sphere of c, as in slamfoundry.minimal. True if it converged.
bool polish(const double Ct[20][10], double c[4]) {
    auto unit = [&] { double s = 1 / std::sqrt(c[0]*c[0] + c[1]*c[1] + c[2]*c[2] + c[3]*c[3]); for (int i = 0; i < 4; i++) c[i] *= s; };
    unit();
    for (int step = 0;; step++) {
        double r[10] = {0}, J[4][10] = {{0}};
        for (int m = 0; m < 20; m++) {
            const int *f = T.three[m];
            double p = c[f[0]], q = c[f[1]], s = c[f[2]], v = p * q * s, d[4] = {0, 0, 0, 0};
            d[f[0]] += q * s; d[f[1]] += p * s; d[f[2]] += p * q;
            const double *k = Ct[m];
            for (int i = 0; i < 10; i++) r[i] += k[i] * v;
            for (int e = 0; e < 4; e++) if (d[e] != 0) for (int i = 0; i < 10; i++) J[e][i] += k[i] * d[e];
        }
        double off = 0;
        for (int i = 0; i < 10; i++) { if (!(r[i] == r[i])) return false; off = std::max(off, std::fabs(r[i])); }
        if (step == 10) return off < 1e-14;
        double A[4][5];
        for (int a = 0; a < 4; a++) {
            for (int b = a; b < 4; b++) {
                double s = c[a] * c[b];
                for (int i = 0; i < 10; i++) s += J[a][i] * J[b][i];
                A[a][b] = A[b][a] = s;
            }
            A[a][4] = 0;
            for (int i = 0; i < 10; i++) A[a][4] += J[a][i] * r[i];
            A[a][a] += 1e-15;
        }
        for (int k = 0; k < 4; k++) for (int q = k + 1; q < 4; q++) {        // positive definite: no pivoting
            double f = A[q][k] / A[k][k];
            for (int b = k; b < 5; b++) A[q][b] -= f * A[k][b];
        }
        double x[4];
        for (int k = 3; k >= 0; k--) {
            x[k] = A[k][4];
            for (int b = k + 1; b < 4; b++) x[k] -= A[k][b] * x[b];
            x[k] /= A[k][k];
        }
        for (int i = 0; i < 4; i++) c[i] -= x[i];
        unit();
        if (off <= 1e-15) return true;                                         // and that step has taken the last bits off
    }
}

// Solutions for one sample of five rows (x1, y1, x2, y2). Writes E (at most ten) and returns how many.
int five_point(const double *x1, const double *x2, double *E) {
    double A[5][9], N[4][9], C[10][20], Ct[20][10], B[10][10], M[EIG][EIG] = {{0}}, lam[EIG];
    for (int k = 0; k < 5; k++) {
        double p[3] = {x1[2*k], x1[2*k+1], 1}, q[3] = {x2[2*k], x2[2*k+1], 1}, s = 0;
        for (int i = 0; i < 9; i++) { A[k][i] = p[i/3] * q[i%3]; s += A[k][i] * A[k][i]; }
        s = 1 / std::sqrt(s);
        for (int i = 0; i < 9; i++) A[k][i] *= s;
    }
    if (!null_space(A, N)) return 0;
    cubics(N, C);
    if (!eliminate(C, B)) return 0;
    for (int r = 0; r < 20; r++) for (int e = 0; e < 10; e++) Ct[r][e] = C[e][r];
    // x times (x^2, xy, xz, y^2, yz, z^2, x, y, z, 1): six cubics, then x^2, xy, xz, x
    for (int r = 0; r < 6; r++) for (int c = 0; c < 10; c++) M[r][c] = -B[r][c];
    M[6][0] = M[7][1] = M[8][2] = M[9][6] = 1;
    int n = 0, m = eigenvalues(M, lam);
    for (int k = 0; k < m; k++) {
        double c[4];
        unknowns(B, lam[k], c);
        if (!polish(Ct, c)) continue;
        for (int i = 0; i < 9; i++) E[9*n+i] = c[0] * N[0][i] + c[1] * N[1][i] + c[2] * N[2][i] + c[3] * N[3][i];
        n++;
    }
    return n;
}
}  // namespace

PYBIND11_MODULE(minimal, mod) {
    mod.def("five_point", [](const Reals &x1, const Reals &x2) {
        for (const Reals *x : {&x1, &x2})
            if (x->ndim() != 3 || x->shape(1) != 5 || x->shape(2) != 2 || x->shape(0) != x1.shape(0)) throw py::value_error("x1 and x2: (S, 5, 2) are needed");
        int64_t S = x1.shape(0);
        std::vector<double> E;
        std::vector<int64_t> s;
        {
            py::gil_scoped_release nogil;
            double out[90];
            for (int64_t k = 0; k < S; k++) {
                int n = five_point(x1.data() + 10 * k, x2.data() + 10 * k, out);
                E.insert(E.end(), out, out + 9 * n);
                s.insert(s.end(), n, k);
            }
        }
        Reals e({(py::ssize_t)s.size(), (py::ssize_t)3, (py::ssize_t)3});
        py::array_t<int64_t> i((py::ssize_t)s.size());
        std::copy(E.begin(), E.end(), e.mutable_data());
        std::copy(s.begin(), s.end(), i.mutable_data());
        return py::make_tuple(e, i);
    });
}
