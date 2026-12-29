// The headers of slamfoundry/_native/core without Python: align a scan to a target cloud (point-to-plane, as the default of
// slamfoundry.frontend.registration.register), take the GICP sums at the pose found, and preintegrate an IMU interval.
//
//     cmake -S examples/cpp -B build/example && cmake --build build/example
//     build/example/align_and_integrate target.txt source.txt imu.txt dt
//
// target.txt, source.txt: "x y z" on each line, metres. imu.txt: "gx gy gz ax ay az" on each line (rad/s, m/s^2), dt seconds apart.
// Every line of the output is a name and its numbers, matrices row by row. tests/test_cpp_example.py holds them to the bits of the
// kernels in Python. register() itself multiplies and solves with BLAS and LAPACK, so its pose agrees to rounding, not to the bit.
#include "core/kdtree.h"
#include "core/preint.h"
#include "core/sums.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>

static std::vector<double> numbers(const char *path, size_t columns) {
    std::ifstream in(path);
    std::vector<double> v;
    for (double x; in >> x;) v.push_back(x);
    if (!in.eof() || v.empty() || v.size() % columns) throw std::runtime_error(std::string("cannot read ") + path);
    return v;
}

static void print(const char *name, const double *v, size_t n) {
    std::printf("%s", name);
    for (size_t k = 0; k < n; ++k) std::printf(" %.17g", v[k]);
    std::printf("\n");
}

// The normals (n, 3) and the plane covariances (n, 3, 3) of a cloud, from its 20 nearest neighbours: registration.Cloud
struct Surface { std::vector<double> N, C; };
static Surface surface(const threads::Team &team, const kdtree::Tree &tree) {
    const int64_t n = tree.t.n;
    std::vector<double> S(9 * n), w(3 * n), V(9 * n);
    tree.covariances(team, 20, S.data());
    if (!kdtree::eigh(team, S.data(), n, w.data(), V.data())) throw std::runtime_error("eigenvectors did not converge");
    Surface out{std::vector<double>(3 * n), std::vector<double>(9 * n)};
    for (int64_t i = 0; i < n; ++i) {
        const double *v = &V[9 * i];                            // eigenvectors in the columns, the smallest first
        for (int r = 0; r < 3; ++r) {
            out.N[3 * i + r] = v[3 * r];
            for (int c = 0; c < 3; ++c) out.C[9 * i + 3 * r + c] = v[3 * r] * 1e-3 * v[3 * c] + v[3 * r + 1] * v[3 * c + 1] + v[3 * r + 2] * v[3 * c + 2];
        }
    }
    return out;
}

// Solves H x = b for a symmetric positive definite H (6 x 6) by Cholesky factorisation; false if H is not
static bool solve(const double (&H)[6][6], const double (&b)[6], double (&x)[6]) {
    double L[6][6] = {};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = H[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i > j) L[i][j] = s / L[j][j];
            else if (s > 0) L[i][i] = std::sqrt(s);
            else return false;
        }
    for (int i = 0; i < 6; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * x[k];
        x[i] = s / L[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = x[i];
        for (int k = i + 1; k < 6; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    return true;
}

// p <- R p + t for points (n, 3)
static std::vector<double> moved(const std::vector<double> &p, const double (&R)[9], const double (&t)[3]) {
    std::vector<double> q(p.size());
    for (size_t i = 0; i < p.size(); ++i) {
        const double *a = &p[i - i % 3], *r = R + 3 * (i % 3);
        q[i] = r[0] * a[0] + r[1] * a[1] + r[2] * a[2] + t[i % 3];
    }
    return q;
}

static void align(const std::vector<double> &target, const std::vector<double> &source) {
    const threads::Team team;                                   // SLAMFOUNDRY_THREADS threads, 1 by default
    const int64_t n = target.size() / 3, m = source.size() / 3;
    kdtree::Tree tree(target.data(), n), own(source.data(), m);
    const Surface at = surface(team, tree), of = surface(team, own);
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, t[3] = {0, 0, 0};
    std::vector<double> normal(3 * m), diff(3 * m), jac(6 * m);
    int it = 0;
    int64_t pairs = 0;
    while (it < 60) {
        ++it;
        const double zero[3] = {0, 0, 0};
        const std::vector<double> turned = moved(source, R, zero);
        pairs = tree.pairs(team, turned.data(), m, t, at.N.data(), 2.0, normal.data(), diff.data(), jac.data());
        if (pairs < 6) break;
        double H[6][6] = {}, g[6] = {}, x[6];
        for (int64_t k = 0; k < pairs; ++k) {
            const double *J = &jac[6 * k], *u = &normal[3 * k], *d = &diff[3 * k], r = u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
            for (int a = 0; a < 6; ++a) {
                g[a] += J[a] * r;
                for (int c = 0; c < 6; ++c) H[a][c] += J[a] * J[c];
            }
        }
        if (!solve(H, g, x)) break;                             // the pairs hold no pose, as those of a single plane
        for (double &a : x) a = -a;                             // the update (rho, phi), applied on the left
        const double *w = x + 3, th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        const double A = th > 1e-8 ? std::sin(th) / th : 1, B = th > 1e-8 ? (1 - std::cos(th)) / (th * th) : 0.5;
        const double K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
        double E[9], ER[9], Et[3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) E[3 * i + j] = (i == j) + A * K[3 * i + j] + B * (K[3 * i] * K[j] + K[3 * i + 1] * K[3 + j] + K[3 * i + 2] * K[6 + j]);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) ER[3 * i + j] = E[3 * i] * R[j] + E[3 * i + 1] * R[3 + j] + E[3 * i + 2] * R[6 + j];
            Et[i] = E[3 * i] * t[0] + E[3 * i + 1] * t[1] + E[3 * i + 2] * t[2] + x[i];
        }
        std::copy_n(ER, 9, R), std::copy_n(Et, 3, t);
        if (std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) < 1e-6 && th < 1e-6) break;
    }
    const double counts[2] = {double(it), double(pairs)};
    print("iterations_pairs", counts, 2);
    print("R", R, 9);
    print("t", t, 3);

    // the information GICP has about this pose: each point of the scan with its nearest one of the target
    const std::vector<double> scan = moved(source, R, t);
    std::vector<double> d(m);
    std::vector<int64_t> j(m), I, J;
    tree.query(team, scan.data(), m, 1, 2.0, d.data(), j.data());
    for (int64_t i = 0; i < m; ++i)
        if (j[i] < n) I.push_back(i), J.push_back(j[i]);
    double H[36], g[6];
    if (!registration::sums(team, false, scan.data(), m, target.data(), n, at.C.data(), of.C.data(), R, I.data(), J.data(), I.size(), H, g))
        throw std::runtime_error("a covariance of a pair has no inverse");
    print("gicp_H", H, 36);
    print("gicp_g", g, 6);
}

static void integrate(const std::vector<double> &imu, double dt) {
    const int64_t n = imu.size() / 6;
    std::vector<double> gyro(3 * n), acc(3 * n);
    for (int64_t k = 0; k < n; ++k)
        for (int a = 0; a < 3; ++a) gyro[3 * k + a] = imu[6 * k + a], acc[3 * k + a] = imu[6 * k + 3 + a];
    const double bias[3] = {0, 0, 0}, sig[4] = {1.7e-4, 2.0e-3, 1.9e-5, 3.0e-3};        // the densities of EuRoC's IMU
    double dR[9], dv[3], dp[3], dR_dbg[9], dv_dbg[9], dv_dba[9], dp_dbg[9], dp_dba[9], S[225];
    preint::preintegrate(gyro.data(), acc.data(), n, dt, bias, bias, sig, true, {dR, dv, dp, dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba, S});
    print("dR", dR, 9);
    print("dv", dv, 3);
    print("dp", dp, 3);
    print("dR_dbg", dR_dbg, 9);
    print("dv_dbg", dv_dbg, 9);
    print("dv_dba", dv_dba, 9);
    print("dp_dbg", dp_dbg, 9);
    print("dp_dba", dp_dba, 9);
    print("cov", S, 225);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s target.txt source.txt imu.txt dt\n", argv[0]);
        return 2;
    }
    try {
        align(numbers(argv[1], 3), numbers(argv[2], 3));
        integrate(numbers(argv[3], 6), std::atof(argv[4]));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
