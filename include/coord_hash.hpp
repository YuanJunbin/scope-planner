// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

#include <cstddef>
#include <cstdint>

#include <openvdb/openvdb.h>

// 64-bit mixing hash for voxel coordinates. Each component is multiplied by
// its own large odd constant and rotated to a different lane before the
// final avalanche, so neighbouring voxels land in unrelated buckets.
struct CoordHash
{
    std::size_t operator()(const openvdb::Coord &c) const noexcept
    {
        auto rotl = [](std::uint64_t v, unsigned r) noexcept
        {
            return (v << r) | (v >> (64u - r));
        };
        std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.x())) * 0x9E3779B97F4A7C15ull;
        h ^= rotl(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.y())) * 0xC2B2AE3D27D4EB4Full, 23u);
        h ^= rotl(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.z())) * 0x165667B19E3779F9ull, 46u);
        h ^= h >> 32;
        h *= 0xD6E8FEB86659FD93ull;
        h ^= h >> 29;
        return static_cast<std::size_t>(h);
    }
};
