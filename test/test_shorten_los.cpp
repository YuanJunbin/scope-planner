// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

// The chain search -> shortening -> corridor on random voxel maps.
//  1. ffa::segmentClearOfGrownCubes agrees with a brute-force distance from
//     the segment to every blocked grown cube near it.
//  2. Every step of a pinch-rule path passes that line of sight.
//  3. Every segment of the shortened path keeps a positive distance from
//     every blocked grown cube, and convexCover returns a corridor that
//     contains the path.
//  4. Contrast: with the plain voxel traversal as line of sight, shortened
//     paths touch grown cubes and convexCover fails on them.
#include "n26_edge.hpp"
#include "path_shorten.hpp"
#include "traj_optimizer/sfc_gen.hpp"

#include <vdb_edt/ray_trace_util.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <queue>
#include <random>
#include <vector>

namespace
{

using openvdb::Coord;

int failures = 0;
#define CHECK(cond, ...)                       \
    do                                         \
    {                                          \
        if (!(cond))                           \
        {                                      \
            if (++failures <= 20)              \
            {                                  \
                std::printf("FAIL: " __VA_ARGS__); \
                std::printf("\n");             \
            }                                  \
        }                                      \
    } while (0)

const double kVoxel = 0.1;                 // metres
const double kGrowth = 1.0e-3;             // metres, corridor builder
const double kLosGrowth = (kGrowth + path_shorten::kTouchPad) / kVoxel; // voxels
const double kRange = 1.0;                 // corridor_range
const double kProgress = 1.0;              // corridor_progress

// A box of voxels; everything outside it is blocked.
struct World
{
    int nx, ny, nz;
    std::vector<char> cells;

    World(int x, int y, int z) : nx(x), ny(y), nz(z), cells(static_cast<size_t>(x) * y * z, 0) {}
    bool inside(const Coord &c) const
    {
        return c.x() >= 0 && c.y() >= 0 && c.z() >= 0 && c.x() < nx && c.y() < ny && c.z() < nz;
    }
    size_t at(const Coord &c) const
    {
        return (static_cast<size_t>(c.x()) * ny + c.y()) * nz + c.z();
    }
    bool blocked(const Coord &c) const { return !inside(c) || cells[at(c)] != 0; }
    void set(const Coord &c)
    {
        if (inside(c))
        {
            cells[at(c)] = 1;
        }
    }
};

World randomWorld(std::mt19937 &rng)
{
    World w(36, 36, 20);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const double density = 0.02 + 0.16 * U(rng);
    for (char &c : w.cells)
    {
        c = U(rng) < density ? 1 : 0;
    }
    std::uniform_int_distribution<int> boxes(0, 12), size(1, 6);
    for (int k = boxes(rng); k > 0; --k)
    {
        const Coord lo(static_cast<int>(U(rng) * w.nx), static_cast<int>(U(rng) * w.ny),
                       static_cast<int>(U(rng) * w.nz));
        const Coord ext(size(rng), size(rng), size(rng));
        for (int x = 0; x < ext.x(); ++x)
            for (int y = 0; y < ext.y(); ++y)
                for (int z = 0; z < ext.z(); ++z)
                    w.set(lo.offsetBy(x, y, z));
    }
    return w;
}

// Dijkstra on the 26-neighbour graph with the pinch rule of n26_edge.hpp.
bool pinchSearch(const World &w, const Coord &start, const Coord &goal, std::vector<Coord> &path)
{
    path.clear();
    const size_t n = w.cells.size();
    std::vector<double> g(n, std::numeric_limits<double>::infinity());
    std::vector<int> parent(n, -1);
    std::vector<Coord> coord_of(n);
    using Item = std::pair<double, size_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
    g[w.at(start)] = 0.0;
    coord_of[w.at(start)] = start;
    open.emplace(0.0, w.at(start));
    while (!open.empty())
    {
        const auto [cost, idx] = open.top();
        open.pop();
        if (cost > g[idx])
        {
            continue;
        }
        const Coord cur = coord_of[idx];
        if (cur == goal)
        {
            for (int i = static_cast<int>(idx); i >= 0; i = parent[i])
            {
                path.push_back(coord_of[i]);
            }
            std::reverse(path.begin(), path.end());
            return true;
        }
        uint32_t blocked_mask = 0;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz)
                    if (w.blocked(cur.offsetBy(dx, dy, dz)))
                        blocked_mask |= 1u << n26::index(dx, dy, dz);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz)
                {
                    const int i = n26::index(dx, dy, dz);
                    if (i == 13 || ((blocked_mask >> i) & 1u) || (blocked_mask & n26::kSideMask[i]))
                    {
                        continue;
                    }
                    const Coord nb = cur.offsetBy(dx, dy, dz);
                    const double c = cost + std::sqrt(static_cast<double>(dx * dx + dy * dy + dz * dz));
                    if (c < g[w.at(nb)])
                    {
                        g[w.at(nb)] = c;
                        parent[w.at(nb)] = static_cast<int>(idx);
                        coord_of[w.at(nb)] = nb;
                        open.emplace(c, w.at(nb));
                    }
                }
    }
    return false;
}

// Distance (voxels) from the segment a->b to the closed cube of half-size
// `half` centred on c, by golden-section search on the convex distance
// along the segment. Independent of the slab test under test.
double segmentCubeDistance(const Coord &a, const Coord &b, const Coord &c, double half)
{
    const Eigen::Vector3d pa(a.x(), a.y(), a.z()), pb(b.x(), b.y(), b.z()), pc(c.x(), c.y(), c.z());
    const auto f = [&](double t)
    {
        return (((pa + t * (pb - pa)) - pc).cwiseAbs() - Eigen::Vector3d::Constant(half)).cwiseMax(0.0).norm();
    };
    double lo = 0.0, hi = 1.0;
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo), f1 = f(x1), f2 = f(x2);
    for (int i = 0; i < 100; ++i)
    {
        if (f1 < f2)
        {
            hi = x2, x2 = x1, f2 = f1, x1 = hi - gr * (hi - lo), f1 = f(x1);
        }
        else
        {
            lo = x1, x1 = x2, f1 = f2, x2 = lo + gr * (hi - lo), f2 = f(x2);
        }
    }
    return std::min({f(0.0), f(1.0), f(0.5 * (lo + hi))});
}

// Smallest distance from the segment to any blocked grown cube, over every
// cell within one voxel of the segment's bounding box.
double bruteClearance(const World &w, const Coord &a, const Coord &b, double growth)
{
    double best = std::numeric_limits<double>::infinity();
    const Coord lo = Coord::minComponent(a, b).offsetBy(-1), hi = Coord::maxComponent(a, b).offsetBy(1);
    for (int x = lo.x(); x <= hi.x(); ++x)
        for (int y = lo.y(); y <= hi.y(); ++y)
            for (int z = lo.z(); z <= hi.z(); ++z)
            {
                const Coord c(x, y, z);
                if (w.blocked(c))
                {
                    best = std::min(best, segmentCubeDistance(a, b, c, 0.5 + growth));
                }
            }
    return best;
}

bool losNew(const World &w, const Coord &a, const Coord &b)
{
    return ffa::segmentClearOfGrownCubes(a, b, kLosGrowth, [&](const Coord &c) { return w.blocked(c); });
}

// The line of sight the shortener used before: end cells checked, then the
// plain traversal between the two cell centres in world coordinates.
bool losPlainTraversal(const World &w, const openvdb::math::Transform &tf, const Coord &a, const Coord &b)
{
    if (w.blocked(a) || w.blocked(b))
    {
        return false;
    }
    return ffa::rayTraceVisitClear(tf, tf.indexToWorld(a), tf.indexToWorld(b),
                                   [&](const Coord &c) { return w.blocked(c); });
}

Eigen::Vector3d toWorld(const Coord &c)
{
    return kVoxel * Eigen::Vector3d(c.x(), c.y(), c.z());
}

// convexCover on the path, with the obstacle box and the surface cubes the
// optimizer would use (TrajOptimizer::computeLocalBBoxFromPath,
// VDBMap::extractInflatedSurfacePointsInBox).
bool buildCover(const World &w, const std::vector<Coord> &path, std::vector<Eigen::MatrixX4d> &hpolys)
{
    std::vector<Eigen::Vector3d> path_world;
    Coord lo = path.front(), hi = path.front();
    for (const Coord &c : path)
    {
        path_world.push_back(toWorld(c));
        lo = Coord::minComponent(lo, c);
        hi = Coord::maxComponent(hi, c);
    }
    const int reach = static_cast<int>(std::ceil((kRange + 0.5 * kVoxel + kGrowth) / kVoxel));
    lo.offset(-reach);
    hi.offset(reach);
    static const int face[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    std::vector<Eigen::Vector3d> points;
    for (int x = lo.x(); x <= hi.x(); ++x)
        for (int y = lo.y(); y <= hi.y(); ++y)
            for (int z = lo.z(); z <= hi.z(); ++z)
            {
                const Coord c(x, y, z);
                if (!w.blocked(c))
                {
                    continue;
                }
                for (const auto &f : face)
                {
                    if (!w.blocked(c.offsetBy(f[0], f[1], f[2])))
                    {
                        points.push_back(toWorld(c));
                        break;
                    }
                }
            }
    const Eigen::Vector3d half = Eigen::Vector3d::Constant(0.5 * kVoxel);
    sfc_gen::convexCover(path_world, points, toWorld(lo) - half, toWorld(hi) + half, kProgress, kRange,
                         hpolys, 1.0e-6, 0.5 * kVoxel + kGrowth);
    return !hpolys.empty();
}

bool coverContainsPath(const std::vector<Coord> &path, const std::vector<Eigen::MatrixX4d> &hpolys)
{
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const Eigen::Vector3d a = toWorld(path[i]), b = toWorld(path[i + 1]);
        const int samples = std::max(2, static_cast<int>((b - a).norm() / 0.01));
        for (int s = 0; s <= samples; ++s)
        {
            const Eigen::Vector3d p = a + (b - a) * (static_cast<double>(s) / samples);
            bool in = false;
            for (const Eigen::MatrixX4d &h : hpolys)
            {
                if ((h.leftCols<3>() * p + h.rightCols<1>()).maxCoeff() <= 1.0e-9)
                {
                    in = true;
                    break;
                }
            }
            if (!in)
            {
                return false;
            }
        }
    }
    return true;
}

Coord randomCoord(const World &w, std::mt19937 &rng)
{
    return Coord(std::uniform_int_distribution<int>(0, w.nx - 1)(rng),
                 std::uniform_int_distribution<int>(0, w.ny - 1)(rng),
                 std::uniform_int_distribution<int>(0, w.nz - 1)(rng));
}

void testKnownCases()
{
    // Face diagonal: clear with both side cells free, blocked by either one,
    // with and without growth.
    for (double g : {0.0, 0.01})
    {
        World w0(8, 8, 8);
        CHECK(ffa::segmentClearOfGrownCubes(Coord(2, 2, 2), Coord(3, 3, 2), g,
                                            [&](const Coord &c) { return w0.blocked(c); }),
              "free face diagonal not clear (g=%g)", g);
        for (const Coord &side : {Coord(3, 2, 2), Coord(2, 3, 2)})
        {
            World w1(8, 8, 8);
            w1.set(side);
            CHECK(!ffa::segmentClearOfGrownCubes(Coord(2, 2, 2), Coord(3, 3, 2), g,
                                                 [&](const Coord &c) { return w1.blocked(c); }),
                  "face diagonal past a blocked side cell is clear (g=%g)", g);
        }
        // (1,1,2) -> (4,2,2) runs through the lattice vertex line at
        // (2.5, 1.5): the four cells around it all touch the segment.
        for (const Coord &side : {Coord(2, 1, 2), Coord(3, 1, 2), Coord(2, 2, 2), Coord(3, 2, 2)})
        {
            World w1(8, 8, 8);
            w1.set(side);
            CHECK(!ffa::segmentClearOfGrownCubes(Coord(1, 1, 2), Coord(4, 2, 2), g,
                                                 [&](const Coord &c) { return w1.blocked(c); }),
                  "segment through an edge past blocked (%d,%d,%d) is clear (g=%g)", side.x(), side.y(),
                  side.z(), g);
        }
        // Body diagonal: each of the six side cells blocks it.
        for (int m = 1; m < 7; ++m)
        {
            World w1(8, 8, 8);
            w1.set(Coord(2 + (m & 1), 2 + ((m >> 1) & 1), 2 + ((m >> 2) & 1)));
            CHECK(!ffa::segmentClearOfGrownCubes(Coord(2, 2, 2), Coord(3, 3, 3), g,
                                                 [&](const Coord &c) { return w1.blocked(c); }),
                  "body diagonal past blocked side cell %d is clear (g=%g)", m, g);
        }
    }
}

} // namespace

int main()
{
    testKnownCases();

    std::mt19937 rng(20261210);
    const openvdb::math::Transform::Ptr tf = openvdb::math::Transform::createLinearTransform(kVoxel);

    // 1. Line of sight against the brute-force clearance.
    long seg_total = 0, seg_clear = 0;
    double min_clear_gap = std::numeric_limits<double>::infinity();
    for (int m = 0; m < 60; ++m)
    {
        const World w = randomWorld(rng);
        for (int k = 0; k < 2500; ++k)
        {
            const Coord a = randomCoord(w, rng);
            Coord b = randomCoord(w, rng);
            if (k % 2 == 0)
            {   // short segments, where most clear ones are
                b = a.offsetBy(std::uniform_int_distribution<int>(-5, 5)(rng),
                               std::uniform_int_distribution<int>(-5, 5)(rng),
                               std::uniform_int_distribution<int>(-5, 5)(rng));
                if (!w.inside(b))
                {
                    continue;
                }
            }
            const bool clear = losNew(w, a, b);
            const double gap = bruteClearance(w, a, b, kLosGrowth);
            ++seg_total;
            if (clear)
            {
                ++seg_clear;
                min_clear_gap = std::min(min_clear_gap, gap);
                CHECK(gap > 1.0e-9, "clear segment (%d,%d,%d)->(%d,%d,%d) is %.3e voxels from a grown cube",
                      a.x(), a.y(), a.z(), b.x(), b.y(), b.z(), gap);
            }
            else
            {
                CHECK(gap < 1.0e-9, "blocked segment (%d,%d,%d)->(%d,%d,%d) clears every grown cube by %.3e voxels",
                      a.x(), a.y(), a.z(), b.x(), b.y(), b.z(), gap);
            }
        }
    }
    std::printf("line of sight vs brute force: %ld segments, %ld clear, smallest clear gap %.3e voxels\n",
                seg_total, seg_clear, min_clear_gap);

    // 2-4. Paths.
    int paths = 0, raw_steps = 0, shortcuts = 0, cover_fail = 0, not_contained = 0;
    int old_touch_paths = 0, old_cover_fail = 0;
    double min_path_gap = std::numeric_limits<double>::infinity();
    double shorten_s = 0.0, shorten_max_s = 0.0;
    size_t longest = 0;
    for (int m = 0; m < 400; ++m)
    {
        const World w = randomWorld(rng);
        Coord start = randomCoord(w, rng), goal = randomCoord(w, rng);
        std::vector<Coord> raw;
        if (w.blocked(start) || w.blocked(goal) || !pinchSearch(w, start, goal, raw) || raw.size() < 3)
        {
            continue;
        }
        ++paths;
        longest = std::max(longest, raw.size());

        for (size_t i = 0; i + 1 < raw.size(); ++i)
        {
            ++raw_steps;
            CHECK(losNew(w, raw[i], raw[i + 1]), "pinch-rule step (%d,%d,%d)->(%d,%d,%d) fails the line of sight",
                  raw[i].x(), raw[i].y(), raw[i].z(), raw[i + 1].x(), raw[i + 1].y(), raw[i + 1].z());
        }

        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<Coord> sparse =
            path_shorten::greedy(raw, [&](const Coord &a, const Coord &b) { return losNew(w, a, b); });
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        shorten_s += dt;
        shorten_max_s = std::max(shorten_max_s, dt);

        CHECK(sparse.front() == raw.front() && sparse.back() == raw.back(), "shortened path lost an end point");
        for (size_t i = 0; i + 1 < sparse.size(); ++i)
        {
            const Coord d = sparse[i + 1] - sparse[i];
            shortcuts += std::max({std::abs(d.x()), std::abs(d.y()), std::abs(d.z())}) > 1 ? 1 : 0;
            // Against the corridor builder's cubes (growth without the pad).
            const double gap = bruteClearance(w, sparse[i], sparse[i + 1], kGrowth / kVoxel);
            min_path_gap = std::min(min_path_gap, gap);
            CHECK(gap > 0.0, "shortened segment (%d,%d,%d)->(%d,%d,%d) touches a grown cube",
                  sparse[i].x(), sparse[i].y(), sparse[i].z(), sparse[i + 1].x(), sparse[i + 1].y(),
                  sparse[i + 1].z());
        }

        std::vector<Eigen::MatrixX4d> hpolys;
        if (!buildCover(w, sparse, hpolys))
        {
            ++cover_fail;
            CHECK(false, "convexCover empty on a shortened path of %zu points", sparse.size());
        }
        else if (!coverContainsPath(sparse, hpolys))
        {
            ++not_contained;
            CHECK(false, "corridor does not contain the shortened path");
        }

        // Contrast: the plain traversal as line of sight.
        const std::vector<Coord> old_sparse = path_shorten::greedy(
            raw, [&](const Coord &a, const Coord &b) { return losPlainTraversal(w, *tf, a, b); });
        bool touches = false;
        for (size_t i = 0; i + 1 < old_sparse.size() && !touches; ++i)
        {
            touches = bruteClearance(w, old_sparse[i], old_sparse[i + 1], kGrowth / kVoxel) <= 0.0;
        }
        if (touches)
        {
            ++old_touch_paths;
            std::vector<Eigen::MatrixX4d> old_polys;
            old_cover_fail += buildCover(w, old_sparse, old_polys) ? 0 : 1;
        }
    }
    std::printf("paths %d (longest %zu nodes), raw steps %d, shortcuts %d\n", paths, longest, raw_steps, shortcuts);
    std::printf("  new line of sight: smallest gap to a grown cube %.3e voxels, cover empty %d, path outside cover %d\n",
                min_path_gap, cover_fail, not_contained);
    std::printf("  plain traversal:   paths touching a grown cube %d, cover empty on those %d\n",
                old_touch_paths, old_cover_fail);
    std::printf("  shortening time: mean %.3f ms, max %.3f ms per path\n",
                paths > 0 ? 1.0e3 * shorten_s / paths : 0.0, 1.0e3 * shorten_max_s);
    CHECK(paths >= 100, "only %d paths found; the maps are too dense for the test to mean anything", paths);
    CHECK(old_touch_paths > 0, "the maps never produce the case the line of sight exists for");

    std::printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
