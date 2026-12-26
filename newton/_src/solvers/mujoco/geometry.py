# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ...geometry import GeoType, ShapeFlags
from ...sim import Model
from .collision_masks import (
    NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT,
    CollisionGraphCompileResult,
    _group_pair_allowed,
    compile_newton_collision_graph,
    compile_newton_collision_groups,
)
from .condim import resolve_shape_condim

_PAIR_CHUNK_SIZE = 16384


@dataclass(frozen=True)
class ShapeLayout:
    """Corresponding Newton shapes in the shared MuJoCo topology."""

    representative_shapes: np.ndarray
    """One existing Newton shape per slot, used to compile the template."""

    world_shapes: np.ndarray
    """Newton shape indices [world, slot], with -1 for absent meshes."""

    body_indices: np.ndarray
    """Template Newton body index per slot, with -1 for static shapes."""

    colliders: np.ndarray
    """Whether the shape in any world collides, per slot."""

    @property
    def has_missing_shapes(self) -> bool:
        return bool(np.any(self.world_shapes < 0))

    def select(self, slots: np.ndarray) -> ShapeLayout:
        return ShapeLayout(
            self.representative_shapes[slots],
            self.world_shapes[:, slots],
            self.body_indices[slots],
            self.colliders[slots],
        )


def build_shape_layout(
    model: Model,
    *,
    skip_visual_only_geoms: bool,
    include_sites: bool,
    required_shapes: set[int],
    match_collision_flags: bool,
) -> ShapeLayout:
    """Match shapes by body and shared geom properties, padding only mesh slots.

    Collision flags only need to match when native MuJoCo contacts use them, since
    all worlds share each slot's contype and conaffinity.
    """
    worlds = model.shape_world.numpy()
    bodies = model.shape_body.numpy()
    types = model.shape_type.numpy()
    # A variant row keeps its role (collider, visual, or site) for every variant it can hold, but
    # may be empty when the solver is built.
    flags = model._shape_option_flags() if model._has_variant_rows else model.shape_flags.numpy()
    body_count = model.body_count // model.world_count
    local_bodies = bodies.copy()
    local_bodies[bodies >= 0] %= body_count
    attrs = model.mujoco
    condim = resolve_shape_condim(model)
    priority = (
        attrs.geom_priority.numpy() if hasattr(attrs, "geom_priority") else np.zeros(model.shape_count, dtype=int)
    )
    mesh_types = (GeoType.MESH, GeoType.CONVEX_MESH)
    sites = (flags & int(ShapeFlags.SITE)) != 0
    colliders = (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    slot_types = np.where(np.isin(types, mesh_types) & ~sites, int(GeoType.MESH), types)
    columns = [local_bodies, slot_types, sites, condim, priority]
    if match_collision_flags:
        columns.append(colliders)
    properties = np.column_stack(columns)
    starts = model.shape_world_start.numpy()
    counts = np.diff(starts[:-1])
    matching_layout = np.all(counts == counts[0])
    if matching_layout:
        world_properties = properties[starts[0] : starts[-2]].reshape(model.world_count, counts[0], properties.shape[1])
        matching_layout = np.all(world_properties == world_properties[:1])
    if matching_layout:
        representatives = np.flatnonzero(worlds <= 0).astype(np.int32)
        mapping = np.tile(representatives, (model.world_count, 1))
        mapping[:, worlds[representatives] == 0] += (starts[:-2] - starts[0])[:, None]
    else:
        # Convert in bulk to avoid NumPy scalar operations for every shape.
        properties = properties.tolist()
        ordinals = [{} for _ in range(model.world_count)]
        slots = {}
        for shape, world in enumerate(worlds.tolist()):
            if world < 0:
                slot_key = ("global", shape)
            else:
                key = tuple(properties[shape])
                ordinal = ordinals[world].get(key, 0)
                ordinals[world][key] = ordinal + 1
                slot_key = (*key, ordinal)
            slots.setdefault(slot_key, []).append((world, shape))
        representatives = np.asarray([shapes[0][1] for shapes in slots.values()], dtype=np.int32)
        mapping = np.full((model.world_count, len(slots)), -1, dtype=np.int32)
        for column, shapes in enumerate(slots.values()):
            for world, shape in shapes:
                mapping[slice(None) if world < 0 else world, column] = shape

    slot_colliders = np.any(colliders[mapping] & (mapping >= 0), axis=0)
    keep = np.where(sites[representatives], include_sites, (not skip_visual_only_geoms) | slot_colliders)
    if required_shapes:
        keep |= np.isin(representatives, list(required_shapes))
    representatives, mapping, slot_colliders = representatives[keep], mapping[:, keep], slot_colliders[keep]
    for column in np.flatnonzero(np.any(mapping < 0, axis=0)):
        shape = representatives[column]
        if types[shape] not in mesh_types or sites[shape]:
            missing_world = int(np.flatnonzero(mapping[:, column] < 0)[0])
            if model._has_variant_rows and model._shape_variant_row.numpy()[shape]:
                raise ValueError(
                    f"SolverMuJoCo found different body variants in world 0 and world {missing_world} for "
                    f"{model.shape_label[shape]!r}; construct it before selecting different variants per world."
                )
            raise ValueError(
                f"SolverMuJoCo shape types mismatch at position {column}: "
                f"world {missing_world} has no matching shape for {model.shape_label[shape]!r}. "
                "Only mesh geoms support differing counts; body, type, friction mode (condim) and priority must match for other shapes"
                + (", as must collision flags with native MuJoCo contacts." if match_collision_flags else ".")
            )
    return ShapeLayout(representatives, mapping, local_bodies[representatives], slot_colliders)


def _layout_collision_excluded_pairs(model: Model, layout: ShapeLayout) -> tuple[np.ndarray, np.ndarray]:
    """Collect unique template exclusions without unpacking all replicated filters."""
    count = len(layout.representative_shapes)
    groups = model.shape_collision_group.numpy()
    slot_groups = groups[layout.representative_shapes]
    present = layout.world_shapes >= 0
    if np.any(groups[layout.world_shapes[present]] != np.broadcast_to(slot_groups, present.shape)[present]):
        raise ValueError("Native MuJoCo collision groups must match across corresponding geom slots.")
    filters = model._shape_collision_filter_pairs
    if not filters:
        return slot_groups, np.empty((0, 2), dtype=np.int32)
    worlds = model.shape_world.numpy()
    shape_to_slot = np.full(model.shape_count, -1, dtype=np.int32)

    if len(layout.world_shapes) == model.world_count > 1 and present.all():
        shape_world_start = model.shape_world_start
        assert shape_world_start is not None
        starts = shape_world_start.numpy()[:-1]
        local = worlds[layout.world_shapes[0]] >= 0
        offsets = (starts[:-1] - starts[0])[:, None] * local
        if np.array_equal(layout.world_shapes, layout.world_shapes[0] + offsets):
            template = filters.repeated_world_pairs(starts)
            if template is not None:
                shape_to_slot[layout.world_shapes[0]] = np.arange(count, dtype=np.int32)
                slots = shape_to_slot[template]
                slots = slots[np.all(slots >= 0, axis=1)]
                slots = slots[layout.body_indices[slots[:, 0]] != layout.body_indices[slots[:, 1]]]
                return slot_groups, np.unique(np.sort(slots, axis=1), axis=0)

    shape_to_slot[layout.world_shapes[present]] = np.broadcast_to(np.arange(count), present.shape)[present]
    excluded_counts: Counter[int] = Counter()
    for pairs in filters.iter_chunks(_PAIR_CHUNK_SIZE):
        pair_worlds = worlds[pairs]
        matching_world = (pair_worlds[:, 0] == pair_worlds[:, 1]) | np.any(pair_worlds < 0, axis=1)
        slots = shape_to_slot[pairs[matching_world]]
        slots = slots[np.all(slots >= 0, axis=1)]
        slots = slots[layout.body_indices[slots[:, 0]] != layout.body_indices[slots[:, 1]]]
        low, high = np.minimum(slots[:, 0], slots[:, 1]), np.maximum(slots[:, 0], slots[:, 1])
        keys, occurrences = np.unique(low.astype(np.int64) * count + high, return_counts=True)
        excluded_counts.update(dict(zip(keys.tolist(), occurrences.tolist(), strict=True)))
    if not excluded_counts:
        return slot_groups, np.empty((0, 2), dtype=np.int32)
    keys = sorted(excluded_counts)
    actual = np.fromiter((excluded_counts[key] for key in keys), dtype=np.int64, count=len(keys))
    excluded = np.column_stack(np.divmod(keys, count)).astype(np.int32)
    # Filter records are unique. A consistent template excludes one physical
    # pair for each world in which both slots exist, or one pair total when
    # both shapes are global. Only mismatches need another membership query.
    missing = ~present.all(axis=0)
    global_shape = worlds[layout.representative_shapes] < 0
    expected = np.full(len(excluded), layout.world_shapes.shape[0], dtype=np.int64)
    expected[global_shape[excluded].all(axis=1)] = 1
    partial = np.flatnonzero(missing[excluded].any(axis=1))
    for start in range(0, len(partial), _PAIR_CHUNK_SIZE):
        portion = partial[start : start + _PAIR_CHUNK_SIZE]
        left, right = excluded[portion].T
        expected[portion] = np.count_nonzero(present[:, left] & present[:, right], axis=0)
    suspect = excluded[actual != expected]
    for world, shapes in enumerate(layout.world_shapes):
        for start in range(0, len(suspect), _PAIR_CHUNK_SIZE):
            pairs = shapes[suspect[start : start + _PAIR_CHUNK_SIZE]]
            pairs = pairs[np.all(pairs >= 0, axis=1)]
            if len(pairs) and not np.all(model.shape_collision_filter_mask(pairs)):
                raise ValueError(
                    f"SolverMuJoCo collision filters differ in world {world}; "
                    "native MuJoCo requires shared exclusions for corresponding geom slots."
                )
    return slot_groups, excluded


def compile_layout_collision_masks(model: Model, layout: ShapeLayout) -> CollisionGraphCompileResult:
    """Map shared collision groups and cross-body exclusions into geom slots."""
    slot_groups, excluded = _layout_collision_excluded_pairs(model, layout)
    if not len(excluded):
        groups_only = compile_newton_collision_groups(slot_groups)
        if groups_only is not None:
            return groups_only
    result = compile_newton_collision_graph(
        slot_groups,
        excluded_pairs=excluded,
        max_shape_count=NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT,
        max_excluded_pair_count=None,
    )
    return result


def compile_layout_collision_exceptions(
    model: Model,
    layout: ShapeLayout,
    *,
    use_geom_excludes: bool = False,
    reserve_flex_bit: bool = False,
    authored_masks: CollisionGraphCompileResult | None = None,
) -> tuple[
    CollisionGraphCompileResult,
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Represent sparse shape filters with body excludes and restored or excluded geom pairs.

    Body pairs use template body indices, static exclusions use representative
    shape and body indices, restored pairs use representative shape indices,
    and sparse geom-level exclusions (when ``use_geom_excludes=True``) use
    representative shape indices. Corresponding worlds must have the same
    effective graph. When given a shared authored mask domain, retain its masks
    and encode only the additional shape filters.
    """
    slot_groups, excluded = _layout_collision_excluded_pairs(model, layout)
    masks = authored_masks if authored_masks is not None else compile_newton_collision_groups(slot_groups)
    group_fallback = masks is None or (
        reserve_flex_bit and np.bitwise_or.reduce(masks.collision_type, initial=np.uint32(0)) == np.uint32(0xFFFFFFFF)
    )
    if group_fallback:
        contype = (slot_groups != 0).astype(np.uint32)
        affinity = contype.copy()
        masks = CollisionGraphCompileResult(contype, affinity, 1, False, None, True)
    else:
        contype, affinity = masks.collision_type, masks.collision_affinity

    # World-owned shapes need distinct fixed MuJoCo bodies for selective excludes.
    owners = layout.body_indices.astype(np.int64, copy=True)
    owners[owners < 0] = -1 - np.flatnonzero(owners < 0)
    by_owner: dict[int, list[int]] = {}
    by_group: dict[int, set[int]] = {}
    for slot, (owner, group) in enumerate(zip(owners, slot_groups, strict=True)):
        if group == 0:
            continue
        by_owner.setdefault(int(owner), []).append(slot)
        by_group.setdefault(int(group), set()).add(int(owner))
    excluded_set = {tuple(map(int, pair)) for pair in excluded}
    owner_pairs: set[tuple[int, int]] = set()
    for a, b in excluded_set:
        owner_a, owner_b = int(owners[a]), int(owners[b])
        if owner_a == owner_b or (owner_a < 0 and owner_b < 0):
            continue
        if (int(contype[a]) & int(affinity[b])) or (int(contype[b]) & int(affinity[a])):
            owner_pairs.add(tuple(sorted((owner_a, owner_b))))
    if group_fallback:
        group_keys = sorted(by_group)
        for i, group_a in enumerate(group_keys):
            for group_b in group_keys[i:]:
                if not _group_pair_allowed(group_a, group_b):
                    for owner_a in by_group[group_a]:
                        for owner_b in by_group[group_b]:
                            if owner_a != owner_b and not (owner_a < 0 and owner_b < 0):
                                owner_pairs.add(tuple(sorted((owner_a, owner_b))))

    body_filters: list[tuple[int, int]] = []
    static_filters: list[tuple[int, int]] = []
    restored: list[tuple[int, int]] = []
    geom_excludes: list[tuple[int, int]] = []
    for owner_a, owner_b in sorted(owner_pairs):
        if use_geom_excludes:
            pair_excluded: list[tuple[int, int]] = []
            has_unexcluded = False
            for a in by_owner[owner_a]:
                for b in by_owner[owner_b]:
                    if not ((int(contype[a]) & int(affinity[b])) or (int(contype[b]) & int(affinity[a]))):
                        continue
                    if tuple(sorted((a, b))) in excluded_set or not _group_pair_allowed(
                        int(slot_groups[a]), int(slot_groups[b])
                    ):
                        pair_excluded.append(
                            (int(layout.representative_shapes[a]), int(layout.representative_shapes[b]))
                        )
                    else:
                        has_unexcluded = True
            if not has_unexcluded:
                if owner_a < 0:
                    static_filters.append((int(layout.representative_shapes[by_owner[owner_a][0]]), owner_b))
                else:
                    body_filters.append((owner_a, owner_b))
            else:
                geom_excludes.extend(pair_excluded)
        else:
            if owner_a < 0:
                static_filters.append((int(layout.representative_shapes[by_owner[owner_a][0]]), owner_b))
            else:
                body_filters.append((owner_a, owner_b))
            for a in by_owner[owner_a]:
                for b in by_owner[owner_b]:
                    if tuple(sorted((a, b))) in excluded_set or not _group_pair_allowed(
                        int(slot_groups[a]), int(slot_groups[b])
                    ):
                        continue
                    if (int(contype[a]) & int(affinity[b])) or (int(contype[b]) & int(affinity[a])):
                        restored.append((int(layout.representative_shapes[a]), int(layout.representative_shapes[b])))
    return masks, body_filters, static_filters, restored, geom_excludes
