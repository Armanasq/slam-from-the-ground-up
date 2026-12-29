// The binding of core/graph.h, where the work is: residuals and Jacobians of slamfoundry.optim.factors.Between. Here the shapes are
// checked and the arrays made.
#include "arrays.h"
#include "core/graph.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = arrays::Cast<double>;
typedef int64_t I;

static py::tuple between(const Reals &Zinv, const Reals &Xi, const Reals &Xj, bool exact, bool jac) {
    const I k = Zinv.ndim() == 3 ? Zinv.shape(1) : 0, m = k ? Zinv.shape(0) : 0;
    if (k != 3 && k != 4) throw py::value_error("Zinv: (m, 3, 3) or (m, 4, 4) is needed");
    for (const Reals *X : {&Zinv, &Xi, &Xj})
        if (X->ndim() != 3 || X->shape(0) != m || X->shape(1) != k || X->shape(2) != k) throw py::value_error("Zinv, Xi and Xj must have one shape");
    const I d = k == 3 ? 3 : 6;
    py::array_t<double> r({m, d}), Ji({jac ? m : 0, d, d}), Jj({jac ? m : 0, d, d});
    const double *z = Zinv.data(), *x = Xi.data(), *y = Xj.data();
    double *e = r.mutable_data(), *a = Ji.mutable_data(), *b = Jj.mutable_data();
    {
        py::gil_scoped_release nogil;
        graph::between(z, x, y, m, k, exact, e, jac ? a : nullptr, jac ? b : nullptr);
    }
    return py::make_tuple(r, Ji, Jj);
}

PYBIND11_MODULE(graph, mod) {
    mod.def("between", &between, py::arg("Zinv"), py::arg("Xi"), py::arg("Xj"), py::arg("exact"), py::arg("jac"));
}
