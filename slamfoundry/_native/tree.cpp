// The bindings of core/kdtree.h, where the work is: the twin of SciPy's k-d tree as slamfoundry.registration asks it, the covariance
// of the neighbours of every point, the twin of registration.local_covariances, their eigenvectors, and the pairs of a
// point-to-plane step. Here the shapes are checked, the arrays made and the interpreter lock released.
#include "arrays.h"
#include "core/kdtree.h"
#include <memory>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Reals = arrays::Cast<double>;
using kdtree::Tree;

static Size points(const Reals &a, const char *what) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw py::value_error(std::string(what) + ": an (N, 3) array is needed");
    return a.shape(0);
}

static std::unique_ptr<Tree> make(const Reals &P) {
    const Size n = points(P, "Tree");
    const double *p = P.data();
    py::gil_scoped_release nogil;
    return std::make_unique<Tree>(p, n);
}

// cKDTree.query's shapes: one column less for k = 1
static py::tuple query(Tree &tree, const Reals &Q, int k, double ub) {
    const Size m = points(Q, "query");
    std::vector<Size> shape{m};
    if (k > 1) shape.push_back(k);
    Reals D(shape);
    py::array_t<int64_t> J(shape);
    double *d = D.mutable_data();
    int64_t *j = J.mutable_data();
    const double *q = Q.data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        tree.query(team, q, m, k, ub, d, j);
    }
    return py::make_tuple(D, J);
}

static py::tuple pairs(Tree &tree, const Reals &Q, const Reals &shift, const Reals &N, double ub) {
    const Size m = points(Q, "pairs");
    const bool shifted = shift.ndim() == 1 && shift.shape(0) == 3;
    if (!shifted || N.ndim() != 2 || N.shape(0) != tree.t.n || N.shape(1) != 3) {
        kdtree::check_points(Q.data(), m, "pairs");            // a bad scan is named first
        throw py::value_error(shifted ? "pairs: one normal for each point of the tree" : "pairs: a shift of 3 numbers is needed");
    }
    Reals normal({m, Size(3)}), diff({m, Size(3)}), jac({m, Size(6)});
    double *nv = normal.mutable_data(), *dv = diff.mutable_data(), *jv = jac.mutable_data();
    const double *q = Q.data(), *s = shift.data(), *nt = N.data();
    const threads::Team team;
    Size n = 0;
    {
        py::gil_scoped_release nogil;
        n = tree.pairs(team, q, m, s, nt, ub, nv, dv, jv);
    }
    return py::make_tuple(normal, diff, jac, n);
}

static Reals covariances(const Tree &tree, int k) {
    const Size n = tree.t.n;
    Reals out({n, Size(3), Size(3)});
    double *S = out.mutable_data();
    const threads::Team team;
    py::gil_scoped_release nogil;
    tree.covariances(team, k, S);
    return out;
}

// None where a number is not finite or a matrix does not converge
static py::object eigh(const Reals &S) {
    if (S.ndim() != 3 || S.shape(1) != 3 || S.shape(2) != 3) throw py::value_error("eigh: an (N, 3, 3) array is needed");
    const Size n = S.shape(0);
    Reals values({n, Size(3)}), vectors({n, Size(3), Size(3)});
    double *w = values.mutable_data(), *v = vectors.mutable_data();
    const double *s = S.data();
    const threads::Team team;
    bool done = false;
    {
        py::gil_scoped_release nogil;
        done = kdtree::eigh(team, s, n, w, v);
    }
    if (!done) return py::none();
    return py::make_tuple(values, vectors);
}

PYBIND11_MODULE(tree, mod) {
    mod.def("eigh", &eigh, py::arg("S"));
    py::class_<Tree>(mod, "Tree")
        .def(py::init(&make), py::arg("P"))
        .def("query", &query, py::arg("Q"), py::arg("k"), py::arg("distance_upper_bound"))
        .def("pairs", &pairs, py::arg("Q"), py::arg("shift"), py::arg("N"), py::arg("distance_upper_bound"))
        .def("covariances", &covariances, py::arg("k"))
        .def("view", [](const Tree &tree) { return py::capsule(&tree.t, kdtree::VIEW); });       // for registration_cuda.cu, which holds the tree meanwhile
}
