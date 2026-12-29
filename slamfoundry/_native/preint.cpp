// The binding of core/preint.h, where the work is: the twin of the loop in slamfoundry.preint.preintegrate for one interval with
// noise. Here the shapes are checked, the arrays made and the interpreter lock released.
#include "arrays.h"
#include "core/preint.h"
#include <string>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Doubles = arrays::Cast<double>;
using idx = py::ssize_t;

static py::tuple preintegrate(const Doubles &gyro, const Doubles &acc, double dt, const Doubles &bg, const Doubles &ba,
                              const Doubles &sig) {
    const auto need = [](bool ok, const char *what) {
        if (!ok) throw py::value_error(std::string("preint: ") + what);
    };
    need(gyro.ndim() == 2 && gyro.shape(1) == 3 && gyro.shape(0) >= 2, "gyro must be (n + 1, 3) with n at least 1");
    need(acc.ndim() == 2 && acc.shape(1) == 3 && acc.shape(0) == gyro.shape(0), "acc must have the shape of gyro");
    need(bg.ndim() == 1 && bg.shape(0) == 3 && ba.ndim() == 1 && ba.shape(0) == 3, "bg and ba must be (3,)");
    need(sig.ndim() == 1 && (sig.shape(0) == 2 || sig.shape(0) == 4), "sig must have 2 densities, or 4 with a bias walk");
    const bool walk = sig.shape(0) == 4;
    const idx m = walk ? 15 : 9;
    using Array = py::array_t<double>;
    Array dR({3, 3}), dv(3), dp(3), dR_dbg({3, 3}), dv_dbg({3, 3}), dv_dba({3, 3}), dp_dbg({3, 3}), dp_dba({3, 3}), S({m, m});
    const preint::Out o{dR.mutable_data(), dv.mutable_data(), dp.mutable_data(), dR_dbg.mutable_data(), dv_dbg.mutable_data(),
                        dv_dba.mutable_data(), dp_dbg.mutable_data(), dp_dba.mutable_data(), S.mutable_data()};
    const double *w = gyro.data(), *a = acc.data(), *g = bg.data(), *b = ba.data(), *s = sig.data();
    const idx samples = gyro.shape(0);
    {
        py::gil_scoped_release release;
        preint::preintegrate(w, a, samples, dt, g, b, s, walk, o);
    }
    return py::make_tuple(dR, dv, dp, dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba, S);
}

PYBIND11_MODULE(preint, m) {
    m.doc() = "Compiled twin of the loop in slamfoundry.preint.preintegrate";
    m.def("preintegrate", &preintegrate, py::arg("gyro"), py::arg("acc"), py::arg("dt"), py::arg("bg"), py::arg("ba"),
          py::arg("sig"), "(dR, dv, dp, dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba, cov) of one interval");
}
