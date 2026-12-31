// What the C++ kernels (ba.cpp) and the CUDA kernel (ba_cuda.cu) of bundle adjustment share in their bindings: the checks of
// their input, and the class of the unformed S. The arithmetic is in core/ba.h.
#pragma once
#include "arrays.h"
#include "core/ba.h"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Doubles = arrays::Cast<double>;
using Ints = arrays::Exact<int64_t>;       // no forcecast: a float index is refused, not cut

inline void need(const py::array &a, std::initializer_list<Size> shape, const char *name) {
    if (a.ndim() != Size(shape.size()) || !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error(std::string("slamfoundry._native.ba: wrong shape of ") + name);
}

inline void need_range(const Ints &a, Size n, const char *name) {
    const int64_t *p = a.data();
    for (Size k = 0; k < a.shape(0); ++k)
        if (p[k] < 0 || p[k] >= n)
            throw py::value_error(std::string("slamfoundry._native.ba: index out of range in ") + name);
}

inline py::array_t<double> zeros(std::vector<Size> shape) {
    py::array_t<double> a(std::move(shape));
    std::fill_n(a.mutable_data(), a.size(), 0.0);
    return a;
}

// The twin of slamfoundry.ba._Iterative.factor: S unformed, and solve for conjugate gradients on it. Made once for the observations; factor
// fills it for each new U, V^-1 and W, and rhs and solve take the number that factor gave, so that a factor replaced since, also by one that
// failed, is refused and never used. It keeps its own F and U, no view of the caller's. One call at a time. Form does the arithmetic:
// ba::Unformed, or the card's in ba_cuda.cu.
template <class Form>
class Unformed {
  public:
    Unformed(const Ints &ci, const Ints &pj, Size C, Size P, Size c) {
        const Size most = INT32_MAX, m = ci.ndim() == 1 ? ci.shape(0) : -1;       // C c c stays far inside 64 bits
        if (C < 0 || C > most || P < 0 || P > most || c < 1 || c > 16) throw py::value_error(module + ": wrong C, P or c");
        need(ci, {m}, "ci"); need(pj, {m}, "pj"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
        cameras = C, points = P, cdim = c, count = m;
        cam.assign(ci.data(), ci.data() + m), pt.assign(pj.data(), pj.data() + m);
    }

    // The number of this factor, for rhs and solve, or 0 where a block of the points or of the preconditioner is not positive definite:
    // there is no factor then, not even the one before.
    Size factor(const Doubles &U, const Doubles &Vi, const Doubles &W, const arrays::Exact<bool> &free) {
        need(U, {cameras, cdim, cdim}, "U"); need(Vi, {points, 3, 3}, "Vi"); need(W, {count, cdim, 3}, "W");
        need(free, {cameras * cdim}, "free");
        const double *u0 = U.data(), *vi = Vi.data(), *w = W.data();
        const bool *f = free.data();
        const threads::Team team;
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> one(busy);
        valid = 0;                                                  // overwritten from here on, whether or not it succeeds
        if (!s) {                                                   // memory is taken and the observations are grouped here, once: U and
            u.resize(cameras * cdim * cdim);                        // Vi have shown that C and P are sizes of real arrays
            held.reset(new bool[cameras * cdim]);
            s.emplace(cameras, cdim, count, points, cam.data(), pt.data());
        }
        std::copy_n(u0, u.size(), u.data());
        std::copy_n(f, cameras * cdim, held.get());
        if (!s->factor(team, u.data(), vi, w, held.get())) return 0;
        return valid = ++made;
    }

    py::array_t<double> rhs(const Doubles &gc, const Doubles &gp, Size number) {
        need(gc, {cameras, cdim}, "gc"); need(gp, {points, 3}, "gp");
        auto b = zeros({cameras * cdim});
        const double *gc0 = gc.data(), *gp0 = gp.data();
        double *b0 = b.mutable_data();
        const threads::Team team;
        const bool there = with(number, [&] { s->rhs(team, gc0, gp0, b0); });
        if (!there) throw py::value_error(module + ": that factor has been replaced");
        return b;
    }

    // (x, products, first and last squared residual, whether S was seen not to be positive definite)
    py::tuple solve(const Doubles &b, double eta, Size most, Size number) {
        need(b, {cameras * cdim}, "b");
        if (!(eta > 0) || most < 0) throw py::value_error(module + ": eta has to be above 0 and most not below");
        auto x = zeros({cameras * cdim});
        const double *b0 = b.data();
        double *x0 = x.mutable_data();
        const threads::Team team;
        ba::Solved e{};
        const bool there = with(number, [&] { e = s->solve(team, b0, eta, most, x0); });
        if (!there) throw py::value_error(module + ": that factor has been replaced");
        return py::make_tuple(x, e.products, e.first, e.last, e.indefinite);
    }

  private:
    // Runs f without the interpreter lock and with busy held, if the factor with this number is the one that is there.
    template <class F> bool with(Size number, F f) {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> one(busy);
        if (number != valid || number == 0) return false;
        f();
        return true;
    }

    const std::string module = Form::module;
    std::vector<int64_t> cam, pt;
    std::vector<double> u;
    std::unique_ptr<bool[]> held;
    std::optional<Form> s;
    std::mutex busy;
    Size cameras = 0, points = 0, cdim = 1, count = 0, made = 0, valid = 0;
};

template <class Form> void def_unformed(py::module_ &mod) {
    py::class_<Unformed<Form>>(mod, "Unformed")
        .def(py::init<const Ints &, const Ints &, Size, Size, Size>(), py::arg("ci"), py::arg("pj"), py::arg("C"), py::arg("P"), py::arg("c"))
        .def("factor", &Unformed<Form>::factor, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("free"))
        .def("rhs", &Unformed<Form>::rhs, py::arg("gc"), py::arg("gp"), py::arg("number"))
        .def("solve", &Unformed<Form>::solve, py::arg("b"), py::arg("eta"), py::arg("most"), py::arg("number"));
}
