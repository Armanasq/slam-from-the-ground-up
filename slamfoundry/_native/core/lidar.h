// Voxel filters and the local map of LiDAR odometry without Python: lidar.cpp binds them, the twins of voxel_keys,
// keep_first_per_voxel, keep_central_per_voxel, voxel_downsample, SciPy's k-d tree and _p2pl_normal_equations. Points are (N, 3),
// row by row. Nothing is checked but what a function says it gives up on: sizes, pointers, a positive voxel, finite queries and
// k >= 1 are the caller's job. N is at most 2^31 - 1. A team (../threads.h) is made by one thread at a time; the queries of a search
// give the same bits with any number of threads.
#pragma once
#include "../threads.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace lidar {

inline int64_t ifloor(double v) {
    const int64_t i = static_cast<int64_t>(v);
    return i - (v < static_cast<double>(i));
}

inline uint64_t bits_of(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

// lio.voxel_keys for the n points of P. False for what is left to NumPy: a coordinate that is not finite, or beyond the 2^20
// voxels that a key can tell apart. It compares on the bits, without a branch, so that the compiler can take two numbers at a time.
constexpr int64_t BLOCK = 256;

#if defined(__GNUC__)
__attribute__((noinline))    // as before the move: a header's inline lets GCC inline it into the three filters
#endif
inline bool voxel_keys(const double *P, int64_t n, double cell, uint64_t *key) {
    constexpr double M = 6755399441055744.0;               // 1.5 * 2^52: adding it rounds to a whole number, held in the low bits
    const uint64_t zero = bits_of(M) - 1048576, limit = bits_of(1048576.0);
    uint64_t v[3 * BLOCK];
    for (; n > 0; n -= BLOCK, P += 3 * BLOCK, key += BLOCK) {
        const int64_t m = std::min(n, BLOCK);
        uint64_t inside = ~uint64_t(0);                    // its top bit falls when |u| >= 2^20 or u is not a number
        for (int64_t i = 0; i < 3 * m; ++i) {
            const double u = P[i] / cell + 0.0, whole = u + M;                     // + 0.0 turns -0 into 0
            inside &= (bits_of(u) & ~uint64_t(0) >> 1) - limit;
            v[i] = bits_of(whole) - zero - (bits_of(u - (whole - M)) >> 63);       // one less where it was rounded up
        }
        if (!(inside >> 63)) return false;
        for (int64_t i = 0; i < m; ++i) key[i] = v[3 * i] << 42 | v[3 * i + 1] << 21 | v[3 * i + 2];
    }
    return true;
}

// The voxels met so far, in a hash table, with their numbers in the order of coming if asked for. Whether a point is the first of
// its voxel is as good as random, so nothing branches on it.
template <bool NUMBERED> class Voxels {
    static constexpr uint64_t NONE = ~uint64_t(0);         // keys have 63 bits
    std::vector<uint64_t> keys;
    std::vector<int32_t> numbers;
    int bits = 10;

    size_t place(uint64_t key) const {                     // where the key is, or where it belongs
        size_t h = key * 0x9E3779B97F4A7C15u >> (64 - bits);
        while ((keys[h] != key) & (keys[h] != NONE)) h = (h + 1) & (keys.size() - 1);
        return h;
    }

    void clear() {
        keys.assign(size_t(1) << bits, NONE);
        if (NUMBERED) numbers.assign(keys.size(), 0);
    }

public:
    int32_t count = 0;

    explicit Voxels(int64_t points) {
        while (bits < 16 && (int64_t(1) << bits) < points) ++bits;
        clear();
    }

    void room_for(int64_t more) {                          // at most a third full, so that the first look mostly decides
        while (3 * (count + more) > static_cast<int64_t>(keys.size())) {
            const std::vector<uint64_t> k = std::move(keys);
            const std::vector<int32_t> n = std::move(numbers);
            ++bits;
            clear();
            for (size_t i = 0; i < k.size(); ++i) {
                if (k[i] == NONE) continue;
                const size_t h = place(k[i]);
                keys[h] = k[i];
                if (NUMBERED) numbers[h] = n[i];
            }
        }
    }

    int32_t add(uint64_t key) {                            // after room_for. The key's number, a new one if it was not there
        const size_t h = place(key);
        const bool first = keys[h] == NONE;
        keys[h] = key;
        int32_t number = 0;
        if (NUMBERED) number = numbers[h] = first ? count : numbers[h];
        count += first;
        return number;
    }
};

// lio.keep_first_per_voxel for n = 1: the rows of the first point of every voxel, in order. Returns their number, or -1.
inline int64_t keep_first(const double *P, int64_t N, double cell, int64_t *rows) {
    Voxels<false> seen(N);
    uint64_t key[BLOCK], last = ~uint64_t(0);
    int32_t at[BLOCK];                                     // the points in another voxel than the one before: a fifth of a scan
    for (int64_t from = 0; from < N; from += BLOCK) {
        const int64_t n = std::min(N - from, BLOCK);
        if (!voxel_keys(P + 3 * from, n, cell, key)) return -1;
        seen.room_for(n);
        int32_t m = 0;
        for (int32_t i = 0; i < n; ++i) at[m] = i, m += key[i] != last, last = key[i];
        for (int32_t j = 0; j < m; ++j) {
            rows[seen.count] = from + at[j];               // stays there if the voxel is new
            seen.add(key[at[j]]);
        }
    }
    return seen.count;
}

// lio.keep_central_per_voxel: the row of the point nearest every voxel's centre (of equals the first), rows in order. Returns their number, or -1.
inline int64_t keep_central(const double *P, int64_t N, double cell, int64_t *rows) {
    Voxels<true> seen(N);
    std::vector<double> best;                              // of each voxel in the order of coming, its smallest squared distance so far
    uint64_t key[BLOCK];
    for (int64_t from = 0; from < N; from += BLOCK) {
        const int64_t n = std::min(N - from, BLOCK);
        if (!voxel_keys(P + 3 * from, n, cell, key)) return -1;
        seen.room_for(n);
        best.resize(seen.count + n);
        for (int64_t i = 0; i < n; ++i) {
            const double *p = P + 3 * (from + i);
            double d = 0;
            for (int c = 0; c < 3; ++c) {
                const double e = p[c] - (std::floor(p[c] / cell) + 0.5) * cell;    // NumPy's operations in NumPy's order
                d += e * e;
            }
            const int32_t before = seen.count, at = seen.add(key[i]);
            if (seen.count != before || d < best[at]) best[at] = d, rows[at] = from + i;
        }
    }
    std::sort(rows, rows + seen.count);
    return seen.count;
}

// registration.voxel_downsample: the mean of the points in every voxel, in the order of the voxels' indices. The sums run in the
// order of the points, as bincount's do. Returns false for what is left to NumPy.
struct Sum { double x, y, z, n; };

inline bool voxel_means(const double *P, int64_t N, double cell, std::vector<Sum> &mean) {
    Voxels<true> seen(N);
    std::vector<Sum> sum;
    std::vector<std::pair<uint64_t, int32_t>> order;
    uint64_t key[BLOCK];
    for (int64_t from = 0; from < N; from += BLOCK) {
        const int64_t n = std::min(N - from, BLOCK);
        if (!voxel_keys(P + 3 * from, n, cell, key)) return false;
        seen.room_for(n);
        sum.resize(seen.count + n, {0, 0, 0, 0});
        order.resize(seen.count + n);
        for (int64_t i = 0; i < n; ++i) {
            order[seen.count] = {key[i], seen.count};      // as in keep_first
            const double *p = P + 3 * (from + i);
            Sum &s = sum[seen.add(key[i])];
            s.x += p[0], s.y += p[1], s.z += p[2], s.n += 1;
        }
    }
    order.resize(seen.count);
    std::sort(order.begin(), order.end());
    mean.clear();
    for (const auto &o : order) {
        const Sum &s = sum[o.second];
        mean.push_back({s.x / s.n, s.y / s.n, s.z / s.n, s.n});
    }
    return true;
}

// ---------- the map ----------

struct Point { double x, y, z; int32_t id, level; };          // level: the voxel's index in z, for the filter
struct Near { double d2; const Point *p; };

// lio._smallest_eigvec, operation by operation. False if the neighbourhood is not a plane (eq-planar).
inline bool plane_normal(double s00, double s01, double s02, double s11, double s12, double s22, double planar_gate,
                         double line_gate, double *n) {
    const double q = (s00 + s11 + s22) / 3;
    const double p1 = s01 * s01 + s02 * s02 + s12 * s12;
    const double p = std::sqrt(((s00 - q) * (s00 - q) + (s11 - q) * (s11 - q) + (s22 - q) * (s22 - q) + 2 * p1) / 6);
    if (p < 1e-15) return false;
    const double b00 = (s00 - q) / p, b11 = (s11 - q) / p, b22 = (s22 - q) / p, b01 = s01 / p, b02 = s02 / p, b12 = s12 / p;
    const double det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
    const double phi = std::acos(std::min(1.0, std::max(-1.0, det / 2))) / 3;
    const double lam = q + 2 * p * std::cos(phi + 2 * M_PI / 3), lmax = q + 2 * p * std::cos(phi);
    if (!(planar_gate * (3 * q - lam - lmax) >= lam && 3 * q - lam - lmax >= line_gate * lmax)) return false;
    const double a00 = s00 - lam, a11 = s11 - lam, a22 = s22 - lam;
    const double c[3][3] = {{s01 * s12 - s02 * a11, s02 * s01 - a00 * s12, a00 * a11 - s01 * s01},
                            {s01 * a22 - s02 * s12, s02 * s02 - a00 * a22, a00 * s12 - s01 * s02},
                            {a11 * a22 - s12 * s12, s12 * s02 - s01 * a22, s01 * s12 - a11 * s02}};
    double best = -1.0;
    int k = 0;
    for (int i = 0; i < 3; ++i) {
        const double nn = c[i][0] * c[i][0] + c[i][1] * c[i][1] + c[i][2] * c[i][2];
        if (nn > best) best = nn, k = i;
    }
    const double s = 1.0 / std::sqrt(best);
    for (int a = 0; a < 3; ++a) n[a] = c[k][a] * s;
    return true;
}

// The plane through k neighbours: its unit normal n and their centroid m; not `ok` if they fail eq-planar. The sums run
// in the order of the neighbours, as in NumPy: another order would give other last bits.
struct Plane {
    double n[3], m[3];
    bool ok;

    void fit(const Near *Q, int k, double planar_gate, double line_gate) {
        double m0 = 0, m1 = 0, m2 = 0;
        for (int a = 0; a < k; ++a) m0 += Q[a].p->x, m1 += Q[a].p->y, m2 += Q[a].p->z;
        m0 /= k, m1 /= k, m2 /= k;
        double s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
        for (int a = 0; a < k; ++a) {
            const double d0 = Q[a].p->x - m0, d1 = Q[a].p->y - m1, d2 = Q[a].p->z - m2;
            s00 += d0 * d0, s01 += d0 * d1, s02 += d0 * d2, s11 += d1 * d1, s12 += d1 * d2, s22 += d2 * d2;
        }
        m[0] = m0, m[1] = m1, m[2] = m2;
        ok = plane_normal(s00, s01, s02, s11, s12, s22, planar_gate, line_gate, n);
    }
};

inline double dist2(const Point &p, const double *q) {
    const double dx = p.x - q[0], dy = p.y - q[1], dz = p.z - q[2];
    return dx * dx + dy * dy + dz * dz;
}

// Whether a comes after the point `id` at squared distance d2: farther, or as far with a higher index
inline bool later(const Near &a, double d2, int32_t id) { return a.d2 > d2 || (a.d2 == d2 && a.p->id > id); }

// The k nearest points found so far, by distance (equal distances: the lower index first), closer than the bound
struct Best {
    Near *near;
    int k, found = 0;
    double r2;                                             // squared distance that a point must beat

    Best(Near *near, int k, double bound) : near(near), k(k), r2(bound * bound) {}

    void offer(const Point &p, const double *q) {
        const double d2 = dist2(p, q);
        if (!(d2 < r2 || (found == k && d2 == r2 && p.id < near[k - 1].p->id))) return;
        int a = found < k ? found++ : k - 1;
        for (; a > 0 && later(near[a - 1], d2, p.id); --a) near[a] = near[a - 1];
        near[a] = {d2, &p};
        if (found == k) r2 = near[k - 1].d2;
    }
};

// The map points in vertical columns of edge `cell`, sorted by height in each. Column (ix, iy) goes to bin
// (ix mod width, iy mod width). Columns that share a bin only cost time, because every point's distance is computed.
class Grid {
public:
    // Of the rows of A followed by those of B: the first n points of every voxel of edge `cell`. Those of them within
    // max_range of the origin o are kept and copied to P, which has room for all rows. Returns their number, or -1 for
    // what is left to NumPy: a coordinate that is not finite or beyond the 2^20 voxels that lio.voxel_keys can tell
    // apart, and more than 100 points per voxel, because counting them scans the column.
    int64_t fill(const double *A, int64_t na, const double *B, int64_t nb, double cell, double n,
                     const double *o, double max_range, double *P) {
        const int64_t N = na + nb;
        const auto row = [&](int64_t i) { return i < na ? A + 3 * i : B + 3 * (i - na); };
        if (n > 100 && n < N) return -1;
        cell_ = cell, limit_ = n;
        while (width_ < 2048 && 2 * width_ * width_ < N) width_ *= 2;
        std::vector<uint64_t> key(N);
        std::vector<int32_t> &first = start_;
        first.assign(width_ * width_ + 1, 0);
        if (!voxel_keys(A, na, cell, key.data()) || !voxel_keys(B, nb, cell, key.data() + na)) return -1;
        for (uint64_t k : key) ++first[bin_of(static_cast<int64_t>(k >> 42), static_cast<int64_t>(k >> 21)) + 1];
        for (size_t b = 1; b < first.size(); ++b) first[b] += first[b - 1];

        std::vector<int32_t> end(first.begin(), first.end() - 1);
        const double far2 = max_range * max_range, wide = 2 * cell;
        pts_.reset(new Point[N]);
        for (int64_t i = 0; i < N; ++i) {              // the filter: each row into its column, numbered by its row of P, or -1
            const int64_t b = bin_of(static_cast<int64_t>(key[i] >> 42), static_cast<int64_t>(key[i] >> 21));
            const int32_t level = static_cast<int32_t>(key[i] & 0x1FFFFF);
            const double *p = row(i);
            int64_t count = 0;
            if (n < N)
                for (int32_t j = first[b]; j < end[b]; ++j) count += shares_voxel(pts_[j], p, level, wide);
            if (!(count < n)) continue;
            const bool near = reach2(p, o) < far2;
            pts_[end[b]++] = {p[0], p[1], p[2], near ? n_++ : -1, level};
            if (near) P = std::copy_n(p, 3, P);
        }

        int32_t used = 0;
        for (size_t b = 0; b + 1 < first.size(); ++b) {    // close the gaps, sort by height
            const int32_t from = used;
            for (int32_t j = first[b]; j < end[b]; ++j)
                if (pts_[j].id >= 0) pts_[used++] = pts_[j];
            if (used - from > 1)
                std::sort(pts_.get() + from, pts_.get() + used, [](const Point &a, const Point &b) { return a.z < b.z; });
            first[b] = from;
        }
        first.back() = used;
        return n_;
    }

    // fill() for a map A that `old` was made of with the same cell and n, in the order of its columns instead of anew: about twice
    // as fast when B is a small part. Returns -2 if A is something else, or has outgrown the columns.
    int64_t grow(const Grid &old, const double *A, int64_t na, const double *B, int64_t nb, double cell, double n,
                     const double *o, double max_range, double *P) {
        const int64_t N = na + nb;
        if (old.cell_ != cell || old.limit_ != n || old.n_ != na || !(n <= 100) ||
            (old.width_ < 2048 && 2 * old.width_ * old.width_ < N)) return -2;
        cell_ = cell, limit_ = n, width_ = old.width_;
        std::vector<uint64_t> key(nb);
        if (!voxel_keys(B, nb, cell, key.data())) return -1;
        const double far2 = max_range * max_range, wide = 2 * cell;
        std::vector<int32_t> number(na);                   // of a row of A: its row of P, or -1
        for (int64_t i = 0; i < na; ++i) {
            const bool near = reach2(A + 3 * i, o) < far2;
            number[i] = near ? n_ : -1;
            std::copy_n(A + 3 * i, 3, P + 3 * n_);
            n_ += near;
        }

        struct Added { Point p; int32_t next; };
        std::vector<Added> added;                          // the rows of B that pass the filter, in one chain for each bin
        std::vector<int32_t> last(width_ * width_, -1);
        for (int64_t i = 0; i < nb; ++i) {
            const int64_t b = bin_of(static_cast<int64_t>(key[i] >> 42), static_cast<int64_t>(key[i] >> 21));
            const int32_t level = static_cast<int32_t>(key[i] & 0x1FFFFF);
            const double *p = B + 3 * i;
            int64_t count = 0;
            for (int32_t j = old.start_[b]; j < old.start_[b + 1]; ++j) count += shares_voxel(old.pts_[j], p, level, wide);
            for (int32_t j = last[b]; j >= 0; j = added[j].next) count += shares_voxel(added[j].p, p, level, wide);
            if (!(count < n)) continue;
            const bool near = reach2(p, o) < far2;
            if (near) std::copy_n(p, 3, P + 3 * n_);
            added.push_back({{p[0], p[1], p[2], near ? n_++ : -1, level}, last[b]});
            last[b] = static_cast<int32_t>(added.size()) - 1;
        }

        start_.resize(width_ * width_ + 1);
        pts_.reset(new Point[n_]);
        int32_t used = 0;
        for (int64_t b = 0; b < width_ * width_; ++b) {
            start_[b] = used;
            for (int32_t j = old.start_[b]; j < old.start_[b + 1]; ++j) {
                const Point &p = old.pts_[j];
                const double *a = A + 3 * p.id;
                if (!((p.x == a[0]) & (p.y == a[1]) & (p.z == a[2]))) return n_ = 0, -2;       // somebody has changed the map
                if (number[p.id] >= 0) pts_[used] = p, pts_[used++].id = number[p.id];
            }
            for (int32_t j = last[b]; j >= 0; j = added[j].next) {
                if (added[j].p.id < 0) continue;
                int32_t at = used++;
                for (; at > start_[b] && pts_[at - 1].z > added[j].p.z; --at) pts_[at] = pts_[at - 1];
                pts_[at] = added[j].p;
            }
        }
        start_[width_ * width_] = used;
        return n_;
    }

    // Calls each(i, neighbours, their number) for every query, with the k nearest points closer than ub: from the threads of the
    // team, for different i at the same time and in no order. One call at a time has the kept candidates. Another one that comes
    // meanwhile does not wait: it searches without them, which gives the same.
    template <class F> void search(const threads::Team &team, const double *Q, int64_t n, int k, double ub, F each) {
        const std::unique_lock<std::mutex> cache(busy_, std::try_to_lock);
        find(team, cache.owns_lock(), Q, n, k, ub, each);
    }

    // The same with planes: each(i, the plane through the k neighbours) for every query that has k, on the calling thread and in
    // the order of the queries, so that sums over them do not depend on the threads. The planes are fitted by the team before. A
    // plane is fitted again only if its neighbours, or their order, are not those of the previous call.
    template <class F> void planes(const threads::Team &team, const double *Q, int64_t n, int k, double ub, double planar_gate,
                                   double line_gate, F each) {
        if (k > n_) return;
        const std::unique_lock<std::mutex> cache(busy_, std::try_to_lock);
        Fits own, &f = cache.owns_lock() ? fits_ : own;
        if (static_cast<int64_t>(f.planes.size()) != n || static_cast<int64_t>(f.ids.size()) != n * k || f.planar != planar_gate ||
            f.line != line_gate) {
            f.planes.resize(n);
            f.ids.assign(n * k, -1);
            f.planar = planar_gate, f.line = line_gate;
        }
        std::vector<char> full(n);                         // whether a query has its k neighbours. A byte each: threads write them
        find(team, cache.owns_lock(), Q, n, k, ub, [&](int64_t i, const Near *near, int found) {
            if (found < k) return;
            full[i] = 1;
            int32_t *ids = &f.ids[i * k];
            bool same = true;
            for (int a = 0; a < k; ++a) same &= ids[a] == near[a].p->id, ids[a] = near[a].p->id;
            if (!same) f.planes[i].fit(near, k, planar_gate, line_gate);
        });
        for (int64_t i = 0; i < n; ++i)
            if (full[i]) each(i, f.planes[i]);
    }

    int64_t size() const { return n_; }

private:
    struct Anchor { double q[3], reach; int n; };
    struct Fits {                                          // the plane of every query and the k neighbours it was fitted to
        std::vector<Plane> planes;
        std::vector<int32_t> ids;
        double planar = 0, line = 0;
    };
    static constexpr int EXTRA = 4;                        // candidates kept beyond the k
    static constexpr int64_t CHUNK = 128;                  // queries that a thread takes at a time

    // Whether q lies in the voxel of the point p of the same bin: another column of the bin is at least width_ - 1 cells away
    static bool shares_voxel(const Point &p, const double *q, int32_t level, double wide) {
        return (p.level == level) & (std::fabs(p.x - q[0]) < wide) & (std::fabs(p.y - q[1]) < wide);
    }

    static double reach2(const double *p, const double *o) {                     // added in the order of einsum
        const double dx = p[0] - o[0], dy = p[1] - o[1], dz = p[2] - o[2];
        return dx * dx + dz * dz + dy * dy;
    }

    int64_t bin_of(int64_t ix, int64_t iy) const { return (ix & (width_ - 1)) * width_ + (iy & (width_ - 1)); }

    void column(int64_t ix, int64_t iy, const double *q, Best &best) const {
        const int64_t b = bin_of(ix, iy);
        for (int32_t j = start_[b]; j < start_[b + 1]; ++j) {
            const double dz = pts_[j].z - q[2];
            if (dz * dz <= best.r2) best.offer(pts_[j], q);
            else if (dz > 0) break;
        }
    }

    // Square rings of columns around the query's own, outwards, until no closer point can exist.
    int nearest(const double *q, int k, double ub, Near *near) const {
        const double u = q[0] / cell_, v = q[1] / cell_;
        if (std::fabs(u) < 1e12 && std::fabs(v) < 1e12) {
            Best best(near, k, ub);
            const int64_t cx = ifloor(u), cy = ifloor(v);
            // Distances to the four sides of the query's column, less what rounding can move a point across a side
            const double slack = 8 * DBL_EPSILON * (std::fabs(q[0]) + std::fabs(q[1]) + cell_ * width_);
            const double x0 = q[0] - cx * cell_ - slack, x1 = (cx + 1) * cell_ - q[0] - slack;
            const double y0 = q[1] - cy * cell_ - slack, y1 = (cy + 1) * cell_ - q[1] - slack;
            const auto gap = [this](int64_t d, double low, double high) {        // to the column d places away
                return d == 0 ? 0.0 : std::max(0.0, d > 0 ? high + (d - 1) * cell_ : low + (-d - 1) * cell_);
            };
            const double side = std::min(std::min(x0, x1), std::min(y0, y1));
            column(cx, cy, q, best);
            for (int64_t r = 1; r <= (width_ - 1) / 2; ++r) {
                const double ring = std::max(0.0, side + (r - 1) * cell_);
                if (ring * ring >= best.r2) return best.found;
                for (int64_t dx = -r; dx <= r; ++dx) {
                    const double gx = gap(dx, x0, x1);
                    for (int64_t dy = -r; dy <= r; dy += std::abs(dx) == r ? 1 : 2 * r) {
                        const double gy = gap(dy, y0, y1);
                        if (gx * gx + gy * gy < best.r2) column(cx + dx, cy + dy, q, best);
                    }
                }
            }
        }
        Best best(near, k, ub);                            // a further ring would visit bins twice: look at every point
        for (int32_t j = 0; j < n_; ++j) best.offer(pts_[j], q);
        return best.found;
    }

    // search(). cached: this call has busy_, and with it the kept candidates. Everything that is kept belongs to one query, so two
    // threads never write to the same; what a search only needs while it runs is made for each chunk
    template <class F> void find(const threads::Team &team, bool cached, const double *Q, int64_t n, int k, double ub, F each) {
        k = std::max(1, std::min(k, n_));                  // there are no more than all points
        const bool keep = cached && n <= (1 << 20) / (k + EXTRA);              // more would take too much memory
        if (keep && (static_cast<int64_t>(anchors_.size()) != n || keep_ != k + EXTRA || ub_ != ub)) {
            keep_ = 0;                                     // so that all is made again should one of these fail
            anchors_.assign(n, Anchor{{0, 0, 0}, -1.0, 0});
            kept_.resize(n * (k + EXTRA));
            keep_ = k + EXTRA, ub_ = ub;
        }
        const int room = keep ? k + EXTRA : 0;
        team.chunks(n, CHUNK, [&](int64_t, int64_t from, int64_t to) {
            std::vector<Near> near(k), wide(room);
            std::vector<double> far(room);                 // squared distances of the candidates of one query
            for (int64_t i = from; i < to; ++i)
                each(i, near.data(), keep ? nearest_kept(i, Q + 3 * i, k, ub, near.data(), wide.data(), far.data())
                                          : nearest(Q + 3 * i, k, ub, near.data()));
        });
    }

    // The same answer, from the candidates kept for query i of the previous call where they still decide it: between two
    // iterations of a registration a point moves by millimetres. The candidates are the nearest points of an earlier
    // position of the query, its anchor. Every other point is at least `reach` from the anchor, so at least
    // reach - |q - anchor| from q, and does not matter if the k-th candidate is closer than that. The candidates stay in the
    // order of the last call, which is mostly still right. wide and d: scratch of keep_ places.
    int nearest_kept(int64_t i, const double *q, int k, double ub, Near *near, Near *wide, double *d) {
        Point *c = kept_.data() + i * keep_;
        Anchor &a = anchors_[i];
        const double mx = q[0] - a.q[0], my = q[1] - a.q[1], mz = q[2] - a.q[2];
        const double moved = std::sqrt(mx * mx + my * my + mz * mz);
        for (bool fresh = false;; fresh = true) {
            for (int j = 0; j < a.n; ++j) d[j] = dist2(c[j], q);
            for (int j = 1; j < a.n; ++j)
                for (int m = j; m > 0 && later({d[m - 1], &c[m - 1]}, d[m], c[m].id); --m) std::swap(d[m - 1], d[m]), std::swap(c[m - 1], c[m]);
            int found = 0;
            while (found < std::min(a.n, k) && d[found] < ub * ub) near[found] = {d[found], &c[found]}, ++found;
            if (fresh || std::sqrt(found == k ? d[k - 1] : ub * ub) + moved < a.reach * (1 - 1e-12)) return found;
            const double further = 1.1 * ub;
            a.n = nearest(q, keep_, further, wide);
            a.reach = a.n == keep_ ? std::sqrt(wide[keep_ - 1].d2) : further;
            std::copy(q, q + 3, a.q);
            for (int j = 0; j < a.n; ++j) c[j] = *wide[j].p;
        }
    }

    double cell_ = 0, limit_ = 0;                          // limit: points per voxel
    int64_t width_ = 64;                                   // a power of two
    int32_t n_ = 0;
    std::unique_ptr<Point[]> pts_;                         // not a vector, which would set 3 MB to zero first
    std::vector<int32_t> start_;                           // the points of bin b are start_[b] to start_[b + 1]
    std::mutex busy_;                                      // of what follows, which the searches change; the rest is set once
    std::vector<Anchor> anchors_;
    std::vector<Point> kept_;
    Fits fits_;
    int keep_ = 0;
    double ub_ = 0;
};

// ---------- point-to-plane normal equations ----------

struct Normal {
    double c;
    const double *o;
    double H[36] = {}, g[6] = {};
    int64_t used = 0;

    void add(const double *P, const Plane &plane) {
        if (!plane.ok) return;
        ++used;
        const double *n = plane.n, *m = plane.m;
        const double r = n[0] * (P[0] - m[0]) + n[1] * (P[1] - m[1]) + n[2] * (P[2] - m[2]);
        const double p0 = P[0] - o[0], p1 = P[1] - o[1], p2 = P[2] - o[2];
        const double t = c * c / (c * c + r * r), w = t * t;
        const double J[6] = {n[0], n[1], n[2], p1 * n[2] - p2 * n[1], p2 * n[0] - p0 * n[2], p0 * n[1] - p1 * n[0]};
        for (int u = 0; u < 6; ++u) {
            g[u] += w * r * J[u];
            for (int v = 0; v < 6; ++v) H[6 * u + v] += w * J[u] * J[v];
        }
    }
};

}  // namespace lidar
