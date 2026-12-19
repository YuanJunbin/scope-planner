// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// Rejection memory of one subgoal context (paper Sec. IV-D): the set
// operations only, with no map, no locking and no logging, so that they can
// be tested on their own (test/test_refutation_memory.cpp). The planner node
// keeps one RefutationMemory per subgoal node and calls these functions under
// its own mutex.
//
//   ancestor_hitpoints          hitpoints that justified the chain of
//                               ancestors down to this context; the guidance
//                               of this context may not pass through them.
//   rejected_viewpoint_voxels   Qrej(S): viewpoint voxels that cannot be
//                               reached while the ancestors stay uncleared.
//   exhausted_hitpoints         Hexh(S): hitpoints that cannot be cleared
//                               while the ancestors stay uncleared.
//   pending_no_good_by_hitpoint what was derived with one more hitpoint h of
//                               this context blocked, stored under h: the
//                               viewpoints this context rejected while trying
//                               to clear h, and the memory of the children
//                               that failed for h. It holds only as long as
//                               h is uncleared and therefore
//                                 - filters the viewpoint candidates of h,
//                                 - is handed to every child created for h,
//                                 - joins the two sets above once h is
//                                   exhausted here,
//                                 - is dropped once h is cleared.

#include <cstddef>
#include <unordered_map>
#include <unordered_set>

#include <openvdb/openvdb.h>

#include "coord_hash.hpp"

namespace ffa
{

struct HitpointKey
{
    openvdb::Coord coord{0, 0, 0};

    bool operator==(const HitpointKey &other) const noexcept
    {
        return coord == other.coord;
    }
};

struct HitpointKeyHash
{
    std::size_t operator()(const HitpointKey &key) const noexcept
    {
        return CoordHash{}(key.coord);
    }
};

struct RefutationMemory
{
    using VoxelSet = std::unordered_set<openvdb::Coord, CoordHash>;
    using HitpointSet = std::unordered_set<HitpointKey, HitpointKeyHash>;

    struct PendingNoGood
    {
        VoxelSet rejected_viewpoint_voxels;
        HitpointSet exhausted_hitpoints;
    };

    // What one promotion moved into the active sets.
    struct Promotion
    {
        bool had_pending = false;       // an entry existed for the hitpoint
        std::size_t stashed_viewpoints = 0;  // size of that entry
        std::size_t stashed_hitpoints = 0;
        std::size_t new_viewpoints = 0;      // of those, not yet active here
        std::size_t new_hitpoints = 0;
    };

    HitpointSet ancestor_hitpoints;
    VoxelSet rejected_viewpoint_voxels;
    HitpointSet exhausted_hitpoints;
    std::unordered_map<HitpointKey, PendingNoGood, HitpointKeyHash> pending_no_good_by_hitpoint;

    // Child creation: the child created for `anchor` blocks `anchor` in
    // addition to the parent's ancestors. It starts from the parent's active
    // sets (downward inheritance) and from what the parent holds under
    // `anchor`, which is where earlier children created for the same hitpoint
    // left their memory (reuse between siblings). Memory the parent holds
    // under other hitpoints is not handed down.
    void inheritFrom(const RefutationMemory &parent, const HitpointKey &anchor)
    {
        ancestor_hitpoints = parent.ancestor_hitpoints;
        ancestor_hitpoints.insert(anchor);
        rejected_viewpoint_voxels = parent.rejected_viewpoint_voxels;
        exhausted_hitpoints = parent.exhausted_hitpoints;
        const auto it = parent.pending_no_good_by_hitpoint.find(anchor);
        if (it != parent.pending_no_good_by_hitpoint.end())
        {
            rejected_viewpoint_voxels.insert(it->second.rejected_viewpoint_voxels.begin(),
                                             it->second.rejected_viewpoint_voxels.end());
            exhausted_hitpoints.insert(it->second.exhausted_hitpoints.begin(),
                                       it->second.exhausted_hitpoints.end());
        }
        pending_no_good_by_hitpoint.clear();
    }

    // Is `viewpoint` ruled out as a candidate for clearing `hitpoint` here:
    // rejected in the active set, or under `hitpoint` itself.
    bool isViewpointRejected(const openvdb::Coord &viewpoint, const HitpointKey &hitpoint) const
    {
        if (rejected_viewpoint_voxels.find(viewpoint) != rejected_viewpoint_voxels.end())
        {
            return true;
        }
        const auto it = pending_no_good_by_hitpoint.find(hitpoint);
        return it != pending_no_good_by_hitpoint.end() &&
               it->second.rejected_viewpoint_voxels.find(viewpoint) !=
                   it->second.rejected_viewpoint_voxels.end();
    }

    // `viewpoint` could not be reached while this context was trying to clear
    // `hitpoint`: recorded under `hitpoint`. Returns true if it was not
    // rejected for that hitpoint before.
    bool rejectViewpoint(const openvdb::Coord &viewpoint, const HitpointKey &hitpoint)
    {
        if (rejected_viewpoint_voxels.find(viewpoint) != rejected_viewpoint_voxels.end())
        {
            return false;
        }
        return pending_no_good_by_hitpoint[hitpoint].rejected_viewpoint_voxels.insert(viewpoint).second;
    }

    // A child created for `dependency` failed: keep its memory under that
    // hitpoint. It does not enter the active sets of this context until
    // promotePending(dependency).
    void stashChild(const HitpointKey &dependency, const RefutationMemory &child)
    {
        PendingNoGood &pending = pending_no_good_by_hitpoint[dependency];
        pending.rejected_viewpoint_voxels.insert(child.rejected_viewpoint_voxels.begin(),
                                                child.rejected_viewpoint_voxels.end());
        pending.exhausted_hitpoints.insert(child.exhausted_hitpoints.begin(),
                                           child.exhausted_hitpoints.end());
    }

    // Upward inheritance: move the memory held under `hitpoint` into the
    // active sets and drop the entry.
    Promotion promotePending(const HitpointKey &hitpoint)
    {
        Promotion out;
        auto it = pending_no_good_by_hitpoint.find(hitpoint);
        if (it == pending_no_good_by_hitpoint.end())
        {
            return out;
        }
        out.had_pending = true;
        out.stashed_viewpoints = it->second.rejected_viewpoint_voxels.size();
        out.stashed_hitpoints = it->second.exhausted_hitpoints.size();
        for (const openvdb::Coord &voxel : it->second.rejected_viewpoint_voxels)
        {
            out.new_viewpoints += rejected_viewpoint_voxels.insert(voxel).second ? 1 : 0;
        }
        for (const HitpointKey &key : it->second.exhausted_hitpoints)
        {
            out.new_hitpoints += exhausted_hitpoints.insert(key).second ? 1 : 0;
        }
        pending_no_good_by_hitpoint.erase(it);
        return out;
    }

    // `hitpoint` enters Hexh(S); the memory held under it is promoted.
    // Returns true if the hitpoint was not exhausted before.
    bool markExhausted(const HitpointKey &hitpoint, Promotion *promotion = nullptr)
    {
        const bool inserted = exhausted_hitpoints.insert(hitpoint).second;
        const Promotion p = promotePending(hitpoint);
        if (promotion)
        {
            *promotion = p;
        }
        return inserted;
    }

    // `hitpoint` is no longer needed (observed cleared): what was derived
    // with it blocked is void.
    void dropPending(const HitpointKey &hitpoint)
    {
        pending_no_good_by_hitpoint.erase(hitpoint);
    }

    // Dependency-triggered invalidation. `cleared(key)` says whether a
    // hitpoint has been observed cleared. Entries held under a cleared
    // hitpoint are dropped one by one. If one of the context's own exhausted
    // hitpoints is cleared, the rejection memory of the context is reset as
    // a whole (ancestors are kept) and true is returned.
    template <class ClearedPredicate>
    bool invalidateCleared(ClearedPredicate cleared)
    {
        for (auto it = pending_no_good_by_hitpoint.begin();
             it != pending_no_good_by_hitpoint.end();)
        {
            if (cleared(it->first))
            {
                it = pending_no_good_by_hitpoint.erase(it);
            }
            else
            {
                ++it;
            }
        }

        bool own_hitpoint_cleared = false;
        for (const HitpointKey &hitpoint : exhausted_hitpoints)
        {
            if (cleared(hitpoint))
            {
                own_hitpoint_cleared = true;
                break;
            }
        }
        if (!own_hitpoint_cleared)
        {
            return false;
        }
        clearRejections();
        return true;
    }

    void clearRejections()
    {
        rejected_viewpoint_voxels.clear();
        exhausted_hitpoints.clear();
        pending_no_good_by_hitpoint.clear();
    }

    bool hasRejections() const
    {
        return !rejected_viewpoint_voxels.empty() ||
               !exhausted_hitpoints.empty() ||
               !pending_no_good_by_hitpoint.empty();
    }

    // Voxels the guidance of this context may not use because their hitpoint
    // is exhausted here.
    VoxelSet exhaustedBlockedSet() const
    {
        VoxelSet blocked;
        for (const HitpointKey &hitpoint : exhausted_hitpoints)
        {
            blocked.insert(hitpoint.coord);
        }
        return blocked;
    }

    // exhaustedBlockedSet() plus the ancestors' hitpoints.
    VoxelSet guidanceBlockedSet() const
    {
        VoxelSet blocked = exhaustedBlockedSet();
        for (const HitpointKey &hitpoint : ancestor_hitpoints)
        {
            blocked.insert(hitpoint.coord);
        }
        return blocked;
    }
};

} // namespace ffa
