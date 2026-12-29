// One step of a registration on the GPU: move the scan, find its neighbours in the target and sum H = J^T J and g = J^T r. The twin of the CPU
// steps of slamfoundry.registration.register for point-to-plane, GICP and NDT. The scan and the target go over once; per step a pose goes
// there and the sums come back. The search is the one of tree.cpp, the terms of a pair those of registration.cpp.
//
// Every sum runs in a fixed order, so that two runs give the same bits: one thread writes the terms of one scan point, one adds up a
// chunk of CHUNK points, and the host adds up the chunks.
#include "arrays.h"
#include "core/registration.h"
#include "core/tree.h"
#include "cuda.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Reals = arrays::Cast<double>;
using kdtree::Near, kdtree::Node, kdtree::Point, kdtree::View, kdtree::VIEW, kdtree::nearest;
using registration::add_pair, registration::unpack;

constexpr int CHUNK = 64, THREADS = 128, TERMS = 28, MOST = 3;       // terms: H 21, g 6, the number of pairs; neighbours at most
enum Method { PLANE, GICP, NDT };

struct Step {                                                        // what a kernel gets: device addresses, and the pose
    View tree;
    int n, k, method;
    double reach;
    const double *P, *C, *A;                                         // scan, its covariances (GICP), and per target point: normal,
    double *terms, *sums;                                            // covariance or information. terms: TERMS rows of n
    double R[9], t[3];
};

__global__ void pairs(const Step s) {                                // one thread per scan point
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n) return;
    const double *q = s.P + 3 * i;
    double p[3], h[21] = {}, b[6] = {}, count;
    for (int a = 0; a < 3; ++a) p[a] = q[0] * s.R[3 * a] + q[1] * s.R[3 * a + 1] + q[2] * s.R[3 * a + 2] + s.t[a];
    Near near[MOST];
    const int found = nearest(s.tree, p, s.k, s.reach, near);
    count = found;
    for (int j = 0; j < found; ++j) {
        const double *u = near[j].p.x;
        const int64_t id = near[j].p.id;
        if (s.method != PLANE) {
            if (!add_pair(s.method == NDT, p, u, s.A + 9 * id, s.C + 9 * i, s.R, h, b)) count = NAN;       // no inverse: the host sees it
            continue;
        }
        const double *n = s.A + 3 * id;
        const double r = n[0] * (p[0] - u[0]) + n[1] * (p[1] - u[1]) + n[2] * (p[2] - u[2]);
        const double J[6] = {n[0], n[1], n[2], p[1] * n[2] - p[2] * n[1], p[2] * n[0] - p[0] * n[2], p[0] * n[1] - p[1] * n[0]};
        for (int x = 0, e = 0; x < 6; ++x) {
            b[x] += J[x] * r;
            for (int y = x; y < 6; ++y) h[e++] += J[x] * J[y];
        }
    }
    for (int e = 0; e < 21; ++e) s.terms[size_t(e) * s.n + i] = h[e];
    for (int e = 0; e < 6; ++e) s.terms[size_t(21 + e) * s.n + i] = b[e];
    s.terms[size_t(27) * s.n + i] = count;
}

__global__ void add_up(const Step s, int chunks) {                   // one thread per chunk and term
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= chunks * TERMS) return;
    const int from = i / TERMS * CHUNK, to = from + CHUNK < s.n ? from + CHUNK : s.n;
    const double *row = s.terms + size_t(i % TERMS) * s.n;
    double sum = 0;
    for (int j = from; j < to; ++j) sum += row[j];
    s.sums[i] = sum;
}

static void need(const Reals &a, std::initializer_list<Size> shape, const char *what) {
    if (a.ndim() != Size(shape.size()) || !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error(std::string("registration_cuda: wrong shape of ") + what);
}

class Match {
    char *memory = nullptr;
    Step s{};
    int chunks = 0;

public:
    Match(const Match &) = delete;
    ~Match() { cudaFree(memory); }

    // method: "point_to_plane", "gicp" or "ndt". tree: a slamfoundry._native.tree.Tree over the target points or cell means; A: one normal,
    // covariance or information for each of them; C: a covariance for each scan point, for GICP only. Pairs are closer than reach.
    Match(const std::string &method, const Reals &P, const py::object &C, const py::object &tree, const Reals &A, double reach) {
        s.method = method == "point_to_plane" ? PLANE : method == "gicp" ? GICP : method == "ndt" ? NDT : throw py::value_error("registration_cuda: unknown method");
        const py::capsule held = tree.attr("view")();
        if (!held.name() || std::string(held.name()) != VIEW) throw py::value_error("registration_cuda: a tree of slamfoundry._native.tree is needed");
        s.tree = *held.get_pointer<View>();
        const Size n = P.ndim() ? P.shape(0) : 0, m = s.tree.n;
        if (n < 1 || n > (1 << 25)) throw py::value_error("registration_cuda: from 1 to 2^25 scan points are needed");
        need(P, {n, 3}, "P");
        if (s.method == PLANE) need(A, {m, 3}, "A"); else need(A, {m, 3, 3}, "A");
        const Reals C_ = s.method == GICP ? Reals::ensure(C) : Reals();
        if (s.method == GICP) { if (!C_) throw py::error_already_set(); need(C_, {n, 3, 3}, "C"); }
        for (const Reals *a : {&P, &A, &C_})
            for (Size i = 0; i < a->size(); ++i)
                if (!std::isfinite(a->data()[i])) throw py::value_error("registration_cuda: every number must be finite");
        s.n = int(n), s.k = s.method == NDT ? 3 : 1, s.reach = std::max(reach, 0.0), chunks = (s.n - 1) / CHUNK + 1;
        const View host = s.tree;
        const double *p = P.data(), *a = A.data(), *c = C_.data();
        const size_t na = A.size(), nc = C_.size();
        py::gil_scoped_release nogil;
        size_t bytes = 0;
        try {
            for (bool place : {false, true}) {                       // once for the size, once for the addresses
                if (place) check(cudaMalloc(&memory, bytes), "allocate");
                bytes = 0;
                const auto room = [&](auto *&to, const auto *from, size_t count) {
                    if (place) {
                        auto *at = reinterpret_cast<std::remove_const_t<std::remove_reference_t<decltype(*to)>> *>(memory + bytes);
                        if (from && count) check(cudaMemcpy(at, from, count * sizeof(*at), cudaMemcpyHostToDevice), "copy to the device");
                        to = at;
                    }
                    bytes += (count * sizeof(*to) + 255) / 256 * 256;
                };
                const double *none = nullptr;
                room(s.P, p, 3 * n), room(s.A, a, na), room(s.C, c, nc);
                room(s.tree.nodes, host.nodes, host.size), room(s.tree.pts, host.pts, host.n);
                room(s.terms, none, size_t(TERMS) * n), room(s.sums, none, size_t(TERMS) * chunks);
            }
        } catch (...) {
            cudaFree(memory);                                        // no destructor runs when a constructor throws
            throw;
        }
    }

    // H (6, 6), g (6) and the number of pairs at pose T (4, 4), or None where a matrix of GICP has no inverse
    py::object sums(const Reals &T) {
        need(T, {4, 4}, "T");
        Step now = s;                                                // on the stack: two threads may ask at once
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) now.R[3 * a + b] = T.at(a, b);
            now.t[a] = T.at(a, 3);
        }
        Reals H({6, 6}), g(6);
        double *h_ = H.mutable_data(), *g_ = g.mutable_data(), total[TERMS] = {};
        {
            py::gil_scoped_release nogil;
            static std::mutex one;                                   // terms and sums serve one call at a time
            std::lock_guard<std::mutex> lock(one);
            pairs<<<(now.n - 1) / THREADS + 1, THREADS>>>(now);
            check(cudaGetLastError(), "start of the search");
            add_up<<<(chunks * TERMS - 1) / THREADS + 1, THREADS>>>(now, chunks);
            check(cudaGetLastError(), "start of the sums");
            std::vector<double> part(size_t(chunks) * TERMS);
            check(cudaMemcpy(part.data(), now.sums, part.size() * sizeof(double), cudaMemcpyDeviceToHost), "copy from the device");
            for (size_t i = 0; i < part.size(); ++i) total[i % TERMS] += part[i];
            unpack(total, total + 21, h_, g_);
        }
        if (std::isnan(total[27])) return py::none();
        return py::make_tuple(H, g, int64_t(total[27]));
    }
};

PYBIND11_MODULE(registration_cuda, mod) {
    py::class_<Match>(mod, "Match")
        .def(py::init<const std::string &, const Reals &, const py::object &, const py::object &, const Reals &, double>(), py::arg("method"),
             py::arg("P"), py::arg("C"), py::arg("tree"), py::arg("A"), py::arg("reach"))
        .def("sums", &Match::sums, py::arg("T"));
}
