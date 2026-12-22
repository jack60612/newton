# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ..geometry import Gaussian, GeoType, raycast
from ..geometry.bvh import BVH_SHAPE_INACTIVE
from ..geometry.ray_opacity import (
    RayOpacityView,
    count_mesh_cutout_rejections,
    make_mesh_cutout_intersection,
    material_index,
)
from . import gaussians, render_optix
from .types import MeshData, RenderConfig, RenderState

if TYPE_CHECKING:
    from ..geometry.optix import OptixShapes


NO_HIT_SHAPE_ID = wp.uint32(0xFFFFFFFF)
MAX_SHAPE_ID = wp.uint32(0xFFFFFFF0)
TRIANGLE_MESH_SHAPE_ID = wp.uint32(0xFFFFFFFD)
PARTICLES_SHAPE_ID = wp.uint32(0xFFFFFFFE)


@wp.struct
class ClosestHit:
    distance: wp.float32
    normal: wp.vec3f
    shape_index: wp.uint32
    bary_u: wp.float32
    bary_v: wp.float32
    # Mesh face index, or particle index for particle hits.
    face_idx: wp.int32
    color: wp.vec3f
    alpha_rejections: wp.int32
    alpha_truncated: wp.bool


@wp.func
def _ray_intersect_mesh_smooth(
    transform: wp.transformf,
    scale: wp.vec3f,
    ray_origin: wp.vec3f,
    ray_direction: wp.vec3f,
    mesh_id: wp.handle,
    shape_mesh_data_id: wp.int32,
    mesh_data: wp.array[MeshData],
    enable_backface_culling: wp.bool,
    max_t: wp.float32,
) -> tuple[wp.float32, wp.vec3f, wp.float32, wp.float32, wp.int32]:
    """Ray-mesh intersection (world-space normal) with optional per-vertex normal interpolation.

    Wraps :func:`~newton._src.geometry.raycast.ray_intersect_mesh`, then when ``shape_mesh_data_id``
    is non-negative and the referenced ``mesh_data`` entry supplies per-vertex normals, replaces the
    triangle face normal with the barycentric interpolation of those vertex normals (smooth shading).
    """
    ray_origin_local, ray_direction_local = raycast.map_ray_to_local(transform, ray_origin, ray_direction, scale)
    t, normal_local, u, v, face = raycast.ray_intersect_mesh(
        ray_origin_local, ray_direction_local, scale, mesh_id, enable_backface_culling, max_t
    )
    if t < 0.0:
        return t, normal_local, u, v, face

    return (
        t,
        _mesh_hit_normal(transform, scale, mesh_id, shape_mesh_data_id, mesh_data, normal_local, face, u, v),
        u,
        v,
        face,
    )


@wp.func
def _mesh_hit_normal(
    transform: wp.transformf,
    scale: wp.vec3f,
    mesh_id: wp.handle,
    shape_mesh_data_id: wp.int32,
    mesh_data: wp.array[MeshData],
    normal_local: wp.vec3f,
    face: wp.int32,
    u: wp.float32,
    v: wp.float32,
) -> wp.vec3f:
    if shape_mesh_data_id > -1:
        normals = mesh_data[shape_mesh_data_id].normals
        if normals.shape[0] > 0:
            n0 = wp.mesh_get_index(mesh_id, face * 3 + 0)
            n1 = wp.mesh_get_index(mesh_id, face * 3 + 1)
            n2 = wp.mesh_get_index(mesh_id, face * 3 + 2)
            vertex_normal = normals[n0] * u + normals[n1] * v + normals[n2] * (1.0 - u - v)
            normal_local = raycast.safe_div_vec3(vertex_normal, scale)

    return wp.normalize(wp.transform_vector(transform, normal_local))


@wp.func
def get_group_roots(group_roots: wp.array[wp.int32], world_index: wp.int32, want_global_world: wp.int32) -> wp.int32:
    if want_global_world != 0:
        return group_roots[group_roots.shape[0] - 1]
    return group_roots[world_index]


def create_count_cutout_rejections(config: RenderConfig, *, shadow: bool) -> wp.Function:
    @wp.func
    def count(
        bvh_shapes_id: wp.uint64,
        group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        shape_enabled: wp.array[wp.uint32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.uint64],
        opacity: RayOpacityView,
        origin: wp.vec3f,
        direction: wp.vec3f,
        max_dist: wp.float32,
    ) -> wp.int32:
        rejected = wp.int32(0)
        for i in range(int(wp.static(2 if config.enable_global_world else 1))):
            root = get_group_roots(group_roots, world_index, i)
            if root < 0:
                continue
            query = wp.bvh_query_ray(bvh_shapes_id, origin, direction, root)
            leaf = wp.int32(0)
            while wp.bvh_query_next(query, leaf, max_dist):
                si = shape_enabled[leaf]
                if si != BVH_SHAPE_INACTIVE:
                    material_id = material_index(wp.int32(si), opacity.shapes, opacity.variants, opacity.shape_variant)
                    if material_id >= 0:
                        local_origin, local_direction = raycast.map_ray_to_local(
                            shape_transforms[si], origin, direction, shape_sizes[si]
                        )
                        material = opacity.materials[material_id]
                        rejected += count_mesh_cutout_rejections(
                            local_origin,
                            local_direction,
                            shape_source_ptr[si],
                            wp.static(not shadow and config.enable_backface_culling) and material.double_sided == 0,
                            max_dist,
                            material,
                            opacity.shape_opacity[si],
                        )
                        if rejected > wp.static(int(config.max_alpha_rejections)):
                            return rejected
        return rejected

    return count


def create_closest_hit_function(
    config: RenderConfig, state: RenderState, with_normal: bool = True, optix: OptixShapes | None = None
) -> wp.Function:
    """Closest hit of a camera ray; without ``with_normal``, only the distance, shape and face are found."""
    shade_gaussians = gaussians.create_shade_function(config, state)
    cutout_intersection = make_mesh_cutout_intersection(with_normal)
    count_cutouts = create_count_cutout_rejections(config, shadow=False)

    @wp.func
    def closest_hit_shape(
        closest_hit: ClosestHit,
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        opacity: RayOpacityView,
        shape_mesh_data_ids: wp.array[wp.int32],
        mesh_data: wp.array[MeshData],
        gaussians_data: wp.array[Gaussian.Data],
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
        camera_forward: wp.vec3f,
    ) -> ClosestHit:
        if bvh_shapes_size:
            # int() makes the bound dynamic in Warp, preventing loop unrolling
            # that duplicates BVH traversal state and increases register pressure.
            for i in range(int(wp.static(2 if config.enable_global_world else 1))):
                group_root = get_group_roots(bvh_shapes_group_roots, world_index, i)
                if group_root < 0:
                    continue

                gaussians_hit = wp.vector(length=wp.static(state.num_gaussians), dtype=wp.uint32)
                num_gaussians_hit = wp.int32(0)

                query = wp.bvh_query_ray(bvh_shapes_id, ray_origin_world, ray_dir_world, group_root)
                shape_index = wp.int32(0)

                while wp.bvh_query_next(query, shape_index, closest_hit.distance):
                    si = shape_enabled[shape_index]
                    if si != BVH_SHAPE_INACTIVE:
                        hit_distance = wp.float32(-1.0)
                        hit_normal = wp.vec3f(0.0)
                        hit_u = wp.float32(0.0)
                        hit_v = wp.float32(0.0)
                        hit_face_id = wp.int32(-1)

                        shape_type = shape_types[si]
                        # Heightfields are triangulated meshes; RenderContext remaps
                        # HFIELD -> MESH, so this branch renders them too.
                        if shape_type == GeoType.MESH:
                            cutout_id = wp.int32(-1)
                            if wp.static(state.has_cutouts):
                                cutout_id = material_index(
                                    wp.int32(si), opacity.shapes, opacity.variants, opacity.shape_variant
                                )
                            if cutout_id >= 0:
                                ray_origin_local, ray_direction_local = raycast.map_ray_to_local(
                                    shape_transforms[si], ray_origin_world, ray_dir_world, shape_sizes[si]
                                )
                                material = opacity.materials[cutout_id]
                                hit_distance, normal_local, hit_u, hit_v, hit_face_id = cutout_intersection(
                                    ray_origin_local,
                                    ray_direction_local,
                                    shape_sizes[si],
                                    shape_source_ptr[si],
                                    wp.static(config.enable_backface_culling) and material.double_sided == 0,
                                    closest_hit.distance,
                                    material,
                                    opacity.shape_opacity[si],
                                )
                                # Rejections are counted after finding the scene-wide closest hit.
                                if wp.static(with_normal):
                                    if hit_distance >= 0.0:
                                        hit_normal = _mesh_hit_normal(
                                            shape_transforms[si],
                                            shape_sizes[si],
                                            shape_source_ptr[si],
                                            shape_mesh_data_ids[si],
                                            mesh_data,
                                            normal_local,
                                            hit_face_id,
                                            hit_u,
                                            hit_v,
                                        )
                            elif wp.static(with_normal):
                                hit_distance, hit_normal, hit_u, hit_v, hit_face_id = _ray_intersect_mesh_smooth(
                                    shape_transforms[si],
                                    shape_sizes[si],
                                    ray_origin_world,
                                    ray_dir_world,
                                    shape_source_ptr[si],
                                    shape_mesh_data_ids[si],
                                    mesh_data,
                                    wp.static(config.enable_backface_culling),
                                    closest_hit.distance,
                                )
                            else:
                                ray_origin_local, ray_direction_local = raycast.map_ray_to_local(
                                    shape_transforms[si], ray_origin_world, ray_dir_world, shape_sizes[si]
                                )
                                hit_distance, _normal, _u, _v, _face = raycast.ray_intersect_mesh_no_normal(
                                    ray_origin_local,
                                    ray_direction_local,
                                    shape_sizes[si],
                                    shape_source_ptr[si],
                                    wp.static(config.enable_backface_culling),
                                    closest_hit.distance,
                                )
                        elif shape_type == GeoType.GAUSSIAN:
                            if num_gaussians_hit < wp.static(state.num_gaussians):
                                gaussians_hit[num_gaussians_hit] = si
                                num_gaussians_hit += 1
                        elif wp.static(with_normal):
                            hit_distance, hit_normal = raycast.ray_intersect_shape(
                                shape_transforms[si],
                                shape_sizes[si],
                                shape_type,
                                ray_origin_world,
                                ray_dir_world,
                                wp.static(config.enable_backface_culling),
                            )
                        else:
                            hit_distance, _normal = raycast.ray_intersect_shape_no_normal(
                                shape_transforms[si],
                                shape_sizes[si],
                                shape_type,
                                ray_origin_world,
                                ray_dir_world,
                                wp.static(config.enable_backface_culling),
                            )

                        if hit_distance >= 0.0 and hit_distance < closest_hit.distance:
                            closest_hit.distance = hit_distance
                            closest_hit.shape_index = si
                            if wp.static(with_normal):
                                closest_hit.normal = hit_normal
                                closest_hit.bary_u = hit_u
                                closest_hit.bary_v = hit_v
                                closest_hit.face_idx = hit_face_id
                                closest_hit.color = wp.vec3f(0.0)

                # Gaussians are shaded after the traversal: nested Warp BVH queries share
                # stack data, and this also skips Gaussians hidden behind other shapes.
                if num_gaussians_hit > 0:
                    for gi in range(num_gaussians_hit):
                        si = gaussians_hit[gi]

                        gaussian_id = int(shape_source_ptr[si])
                        hit_distance, hit_normal, hit_color = shade_gaussians(
                            shape_transforms[si],
                            shape_sizes[si],
                            ray_origin_world,
                            ray_dir_world,
                            camera_forward,
                            gaussians_data[gaussian_id],
                            closest_hit.distance,
                        )

                        if hit_distance >= 0.0 and hit_distance < closest_hit.distance:
                            closest_hit.distance = hit_distance
                            closest_hit.shape_index = si
                            if wp.static(with_normal):
                                closest_hit.normal = hit_normal
                                closest_hit.color = hit_color

        return closest_hit

    @wp.func
    def closest_hit_particles(
        closest_hit: ClosestHit,
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
    ) -> ClosestHit:
        if bvh_particles_size:
            for i in range(int(wp.static(2 if config.enable_global_world else 1))):
                group_root = get_group_roots(bvh_particles_group_roots, world_index, i)
                if group_root < 0:
                    continue

                query = wp.bvh_query_ray(bvh_particles_id, ray_origin_world, ray_dir_world, group_root)
                si = wp.int32(0)

                while wp.bvh_query_next(query, si, closest_hit.distance):
                    if topology_particle_mask[si]:
                        continue

                    hit_distance, hit_normal = raycast.ray_intersect_particle_sphere(
                        ray_origin_world,
                        ray_dir_world,
                        particles_position[si],
                        particles_radius[si],
                    )

                    if hit_distance >= 0.0 and hit_distance < closest_hit.distance:
                        closest_hit.distance = hit_distance
                        closest_hit.shape_index = PARTICLES_SHAPE_ID
                        if wp.static(with_normal):
                            closest_hit.normal = hit_normal
                            closest_hit.face_idx = si

        return closest_hit

    @wp.func
    def closest_hit_triangle_mesh(
        closest_hit: ClosestHit,
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
    ) -> ClosestHit:
        if triangle_mesh_id:
            # The triangle mesh is in world space.
            for i in range(int(wp.static(2 if config.enable_global_world else 1))):
                group_root = get_group_roots(triangle_mesh_group_roots, world_index, i)
                if group_root < 0:
                    continue

                if wp.static(with_normal):
                    hit_distance, hit_normal, bary_u, bary_v, face_idx = raycast.ray_intersect_mesh(
                        ray_origin_world,
                        ray_dir_world,
                        wp.vec3f(1.0),
                        triangle_mesh_id,
                        wp.static(config.enable_backface_culling),
                        closest_hit.distance,
                        group_root,
                    )
                else:
                    hit_distance, hit_normal, bary_u, bary_v, face_idx = raycast.ray_intersect_mesh_no_normal(
                        ray_origin_world,
                        ray_dir_world,
                        wp.vec3f(1.0),
                        triangle_mesh_id,
                        wp.static(config.enable_backface_culling),
                        closest_hit.distance,
                        group_root,
                    )
                if hit_distance >= 0.0:
                    closest_hit.distance = hit_distance
                    closest_hit.shape_index = TRIANGLE_MESH_SHAPE_ID
                    # Albedo-only renders also need the face when textures are disabled.
                    closest_hit.face_idx = face_idx
                    if wp.static(with_normal):
                        # Shade the visible side when backface culling is disabled.
                        if wp.dot(hit_normal, ray_dir_world) > 0.0:
                            hit_normal = -hit_normal
                        closest_hit.normal = hit_normal
                        closest_hit.bary_u = bary_u
                        closest_hit.bary_v = bary_v

        return closest_hit

    if optix is not None:
        closest_hit_shape = render_optix.create_closest_hit(config, state, optix)

    @wp.func
    def closest_hit(
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        max_distance: wp.float32,
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        opacity: RayOpacityView,
        shape_mesh_data_ids: wp.array[wp.int32],
        mesh_data: wp.array[MeshData],
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        gaussians_data: wp.array[Gaussian.Data],
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
        camera_forward: wp.vec3f,
    ) -> ClosestHit:
        closest_hit = ClosestHit()
        closest_hit.distance = max_distance
        closest_hit.shape_index = NO_HIT_SHAPE_ID
        closest_hit.color = wp.vec3f(0.0)
        closest_hit.alpha_rejections = 0
        closest_hit.alpha_truncated = False

        closest_hit = closest_hit_triangle_mesh(
            closest_hit, triangle_mesh_id, triangle_mesh_group_roots, world_index, ray_origin_world, ray_dir_world
        )

        closest_hit = closest_hit_shape(
            closest_hit,
            bvh_shapes_size,
            bvh_shapes_id,
            bvh_shapes_group_roots,
            world_index,
            shape_enabled,
            shape_types,
            shape_sizes,
            shape_transforms,
            shape_source_ptr,
            opacity,
            shape_mesh_data_ids,
            mesh_data,
            gaussians_data,
            ray_origin_world,
            ray_dir_world,
            camera_forward,
        )
        if closest_hit.alpha_truncated:
            return closest_hit

        if wp.static(config.enable_particles) and wp.static(state.has_particles):
            closest_hit = closest_hit_particles(
                closest_hit,
                bvh_particles_size,
                bvh_particles_id,
                bvh_particles_group_roots,
                world_index,
                particles_position,
                particles_radius,
                topology_particle_mask,
                ray_origin_world,
                ray_dir_world,
            )
        if wp.static(state.has_cutouts and optix is None) and bvh_shapes_size:
            closest_hit.alpha_rejections = count_cutouts(
                bvh_shapes_id,
                bvh_shapes_group_roots,
                world_index,
                shape_enabled,
                shape_sizes,
                shape_transforms,
                shape_source_ptr,
                opacity,
                ray_origin_world,
                ray_dir_world,
                closest_hit.distance,
            )
            closest_hit.alpha_truncated = closest_hit.alpha_rejections > wp.static(int(config.max_alpha_rejections))

        return closest_hit

    return closest_hit


def create_first_hit_function(
    config: RenderConfig, state: RenderState, optix: OptixShapes | None = None
) -> wp.Function:

    cutout_intersection = make_mesh_cutout_intersection(False)
    count_cutouts = create_count_cutout_rejections(config, shadow=True)

    @wp.func
    def first_hit_shape(
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        opacity: RayOpacityView,
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
        max_dist: wp.float32,
    ) -> tuple[wp.bool, wp.bool]:
        best = max_dist
        if bvh_shapes_size:
            for i in range(int(wp.static(2 if config.enable_global_world else 1))):
                group_root = get_group_roots(bvh_shapes_group_roots, world_index, i)
                if group_root < 0:
                    continue

                query = wp.bvh_query_ray(bvh_shapes_id, ray_origin_world, ray_dir_world, group_root)
                shape_index = wp.int32(0)

                while wp.bvh_query_next(query, shape_index, best):
                    si = shape_enabled[shape_index]
                    if si != BVH_SHAPE_INACTIVE:
                        hit_dist = wp.float32(-1)

                        shape_type = shape_types[si]
                        # Heightfields are triangulated meshes; RenderContext remaps
                        # HFIELD -> MESH, so this branch renders them too.
                        if shape_type == GeoType.MESH:
                            ray_origin_local, ray_direction_local = raycast.map_ray_to_local(
                                shape_transforms[si], ray_origin_world, ray_dir_world, shape_sizes[si]
                            )
                            cutout_id = wp.int32(-1)
                            if wp.static(state.has_cutouts):
                                cutout_id = material_index(
                                    wp.int32(si), opacity.shapes, opacity.variants, opacity.shape_variant
                                )
                            if cutout_id >= 0:
                                hit_dist, _normal, _u, _v, _face = cutout_intersection(
                                    ray_origin_local,
                                    ray_direction_local,
                                    shape_sizes[si],
                                    shape_source_ptr[si],
                                    False,
                                    best,
                                    opacity.materials[cutout_id],
                                    opacity.shape_opacity[si],
                                )
                            else:
                                if wp.static(state.has_cutouts):
                                    hit_dist, _normal, _u, _v, _face = raycast.ray_intersect_mesh_no_normal(
                                        ray_origin_local,
                                        ray_direction_local,
                                        shape_sizes[si],
                                        shape_source_ptr[si],
                                        False,
                                        best,
                                    )
                                else:
                                    hit_dist = raycast.ray_intersect_mesh_anyhit(
                                        ray_origin_local,
                                        ray_direction_local,
                                        shape_source_ptr[si],
                                        best,
                                    )
                        else:
                            hit_dist, _normal = raycast.ray_intersect_shape_no_normal(
                                shape_transforms[si],
                                shape_sizes[si],
                                shape_type,
                                ray_origin_world,
                                ray_dir_world,
                                wp.static(config.enable_backface_culling),
                            )
                        if hit_dist > -1 and hit_dist < best:
                            if wp.static(not state.has_cutouts):
                                return True, False
                            best = hit_dist
        if wp.static(state.has_cutouts):
            if bvh_shapes_size:
                rejected = count_cutouts(
                    bvh_shapes_id,
                    bvh_shapes_group_roots,
                    world_index,
                    shape_enabled,
                    shape_sizes,
                    shape_transforms,
                    shape_source_ptr,
                    opacity,
                    ray_origin_world,
                    ray_dir_world,
                    best,
                )
                if rejected > wp.static(int(config.max_alpha_rejections)):
                    return False, True
        return best < max_dist, False

    @wp.func
    def first_hit_particles(
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
        max_dist: wp.float32,
    ) -> wp.float32:
        best = max_dist
        if bvh_particles_size:
            for i in range(int(wp.static(2 if config.enable_global_world else 1))):
                group_root = get_group_roots(bvh_particles_group_roots, world_index, i)
                if group_root < 0:
                    continue

                query = wp.bvh_query_ray(bvh_particles_id, ray_origin_world, ray_dir_world, group_root)
                si = wp.int32(0)

                while wp.bvh_query_next(query, si, best):
                    if topology_particle_mask[si]:
                        continue

                    hit_dist, _normal = raycast.ray_intersect_particle_sphere(
                        ray_origin_world,
                        ray_dir_world,
                        particles_position[si],
                        particles_radius[si],
                    )

                    if hit_dist > -1.0 and hit_dist < best:
                        best = hit_dist
        return best

    @wp.func
    def first_hit_triangle_mesh(
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
        max_dist: wp.float32,
    ) -> wp.float32:
        best = max_dist
        if triangle_mesh_id:
            # Triangle mesh is in world space.
            for i in range(int(wp.static(2 if config.enable_global_world else 1))):
                group_root = get_group_roots(triangle_mesh_group_roots, world_index, i)
                if group_root < 0:
                    continue

                hit_dist, _normal, _u, _v, _face = raycast.ray_intersect_mesh_no_normal(
                    ray_origin_world,
                    ray_dir_world,
                    wp.vec3f(1.0),
                    triangle_mesh_id,
                    False,
                    best,
                    group_root,
                )
                if hit_dist >= 0.0 and hit_dist < best:
                    best = hit_dist
        return best

    if optix is not None:
        first_hit_shape = render_optix.create_first_hit(config, state, optix)

    @wp.func
    def first_hit(
        bvh_shapes_size: wp.int32,
        bvh_shapes_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_particles_size: wp.int32,
        bvh_particles_id: wp.handle,
        bvh_particles_group_roots: wp.array[wp.int32],
        world_index: wp.int32,
        shape_enabled: wp.array[wp.uint32],
        shape_types: wp.array[wp.int32],
        shape_sizes: wp.array[wp.vec3f],
        shape_transforms: wp.array[wp.transformf],
        shape_source_ptr: wp.array[wp.handle],
        opacity: RayOpacityView,
        particles_position: wp.array[wp.vec3f],
        particles_radius: wp.array[wp.float32],
        topology_particle_mask: wp.array[wp.bool],
        triangle_mesh_id: wp.handle,
        triangle_mesh_group_roots: wp.array[wp.int32],
        ray_origin_world: wp.vec3f,
        ray_dir_world: wp.vec3f,
        max_distance: wp.float32,
    ) -> tuple[wp.bool, wp.bool]:
        best = first_hit_triangle_mesh(
            triangle_mesh_id, triangle_mesh_group_roots, world_index, ray_origin_world, ray_dir_world, max_distance
        )
        if wp.static(config.enable_particles) and wp.static(state.has_particles):
            best = first_hit_particles(
                bvh_particles_size,
                bvh_particles_id,
                bvh_particles_group_roots,
                world_index,
                particles_position,
                particles_radius,
                topology_particle_mask,
                ray_origin_world,
                ray_dir_world,
                best,
            )

        hit, truncated = first_hit_shape(
            bvh_shapes_size,
            bvh_shapes_id,
            bvh_shapes_group_roots,
            world_index,
            shape_enabled,
            shape_types,
            shape_sizes,
            shape_transforms,
            shape_source_ptr,
            opacity,
            ray_origin_world,
            ray_dir_world,
            best,
        )
        if truncated:
            return False, True
        return hit or best < max_distance, False

    return first_hit
