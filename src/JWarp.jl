"""Julia kernels, spatial queries, differentiation and numerical tools for CPU and GPU arrays."""
module JWarp

import Adapt, Atomix, LinearAlgebra, Random, StaticArrays
import LinearAlgebra: normalize
using LinearAlgebra: dot, cross, norm, diag, det, tr
import KernelAbstractions: get_backend, CPU, StaticSize, DynamicSize
using KernelAbstractions:
    @kernel, @index, @localmem, @private, @uniform, @groupsize, @synchronize, synchronize

# Re-export an already maintained, cross-backend kernel programming model.
export @kernel, @index, @localmem, @private, @uniform, @groupsize, @synchronize
export @kernel_struct

export Vec3SoA, aos, atomic_add!, atomic_sub!, atomic_min!, atomic_max!
export Vec2, Vec3, Vec4, Vec2f, Vec3f, Vec4f, Vec2d, Vec3d, Vec4d
export dot3, cross3, norm3, normalize3, dot, cross, norm, normalize, length_sq, cw_mul, cw_div, lerp
export Mat22, Mat33, Mat44, Mat22f, Mat33f, Mat44f, Mat22d, Mat33d, Mat44d
export matrix_from_cols, matrix_from_rows, skew, outer, ddot
export diag, det, tr, qr3, eig3, svd2, svd3
export Quat, Quatf, Quatd, quat_identity, quat_inverse, quat_rotate, quat_rotate_inv
export quat_between_vectors
export quat_from_axis_angle, quat_to_axis_angle, quat_rpy, quat_to_rpy, quat_slerp, quat_twist
export quat_from_matrix, quat_to_matrix, quat_from_euler, quat_to_euler
export quat_twist_angle, quat_twist_angle_signed
export Transform, Transformf, Transformd, transform_identity, transform_inverse, transform_multiply
export transform_get_translation, transform_get_rotation, transform_point, transform_vector
export transform_to_matrix, transform_from_matrix, transform_compose, transform_decompose
export SpatialVector, SpatialVectorf, SpatialVectord, SpatialMatrix, SpatialMatrixf, SpatialMatrixd
export spatial_top, spatial_bottom, velocity_at_point
export spatial_cross, spatial_cross_dual, spatial_dot, spatial_adjoint, transform_twist, transform_wrench
export SpatialJacobianPlan, spatial_jacobian, spatial_jacobian!, spatial_inertia, spatial_mass
export sphere_sdf, sphere_sdf_gradient, plane_sdf
export box_sdf, box_sdf_gradient, capsule_sdf, capsule_sdf_gradient
export AABB, overlaps, ray_aabb_hit, ray_plane_hit, closest_point_segment, closest_point_edge_edge
export TrianglePoint, closest_point_triangle, TriangleHit, ray_triangle_hit
export intersect_aabb_aabb, intersect_seg_aabb, intersect_tri_aabb
export intersect_seg_tri, intersect_tri_tri, intersect_tri_tri_self
export SphereContact, sphere_sphere_contact, RayHit, ray_sphere_hit
export BVH, bvh_query_aabb, bvh_query_sphere, bvh_query_ray, refit!
export bvh_get_group_root, mesh_get_group_root
export Mesh, MeshQueryRay, MeshQueryPoint, mesh_query_ray, mesh_query_ray_anyhit
export mesh_query_point, mesh_query_point_no_sign, mesh_query_aabb, mesh_query_sphere
export mesh_query_ray_count_intersections, mesh_query_furthest_point_no_sign, mesh_winding_number
export mesh_query_point_sign_parity, mesh_query_point_sign_normal, mesh_query_point_sign_winding_number
export mesh_eval_position, mesh_eval_velocity, mesh_eval_face_normal, mesh_get_bvh
export mesh_get_index, mesh_get_point, mesh_get_velocity, batch_mesh_rays!, batch_mesh_points!
export mesh_sdf, mesh_sdf_gradient, batch_mesh_distances!
export count_mesh_intersections!, mesh_intersections
export HashGrid, rebuild!, hash_grid_query, hash_grid_point_id, count_neighbors!
export Tape, record!, backward!, jvp, gradient, zero_grad!, reset!, tape_bytes
export Adam, SGD, step!
export P1Space, fem_cell_geometry, fem_assemble, fem_assemble!, fem_gradient!, fem_dirichlet!
export fem_boundary, fem_boundary_mask
export BSRMatrix, bsr_from_triplets, bsr_nnz, bsr_diag, bsr_get_diag, bsr_transposed, bsr_mv!
export BSRAssemblyPlan, bsr_assemble!
export bsr_block_index, bsr_row_index, bsr_axpy, bsr_axpy!, bsr_mm, bsr_mm!
export array_sum, array_sum!, array_inner, array_inner!, CGWorkspace, CGResult, cg!, jacobi_preconditioner
export KrylovResult, CRWorkspace, BiCGStabWorkspace, GMRESWorkspace, cr!, bicgstab!, gmres!, solve_spd!
export lower_bound, array_scan!, sort_pairs!, segmented_sort_pairs!, runlength_encode!
export IndexPlan, IndexedArray, array_gather!, array_scatter_add!
export WarpRNG, rand_init, randu, randi, randf, sample_cdf, sample_triangle
export sample_unit_square, sample_unit_cube, sample_unit_ring, sample_unit_disk
export sample_unit_sphere_surface,
    sample_unit_sphere, sample_unit_hemisphere_surface, sample_unit_hemisphere
export tile_matmul!
export Volume, VolumeInterpolation, VOLUME_CLOSEST, VOLUME_LINEAR, volume_voxel_count
export IndexVolume, volume_voxels, volume_field, volume_sample_index, volume_sample_grad_index
export volume_index_to_world, volume_index_to_world_dir, volume_world_to_index, volume_world_to_index_dir
export volume_lookup_index,
    volume_lookup, volume_store!, volume_sample, volume_sample_grad, volume_sample_world_grad
export volume_sample_world, batch_volume_sample!
export Texture, Texture1D, Texture2D, Texture3D, TextureFilterMode, TextureAddressMode
export TEXTURE_CLOSEST, TEXTURE_LINEAR, TEXTURE_WRAP, TEXTURE_CLAMP, TEXTURE_MIRROR, TEXTURE_BORDER
export texture_copy!, texture_sample, texture_sample_grad, batch_texture_sample!
export launch!, integrate_particles!, batch_sphere_contacts!
export Launch, set_params!, set_param!

include("math.jl")
include("random.jl")
include("rotations.jl")
include("factorizations.jl")
include("spatial.jl")
include("tape.jl")
include("runtime.jl")
include("launch.jl")
include("soa.jl")
include("geometry.jl")
include("triangles.jl")
include("intersections.jl")
include("bvh.jl")
include("bvh_groups.jl")
include("morton.jl")
include("mesh.jl")
include("mesh_queries.jl")
include("mesh_distance.jl")
include("mesh_rays.jl")
include("mesh_groups.jl")
include("mesh_intersections.jl")
include("hashgrid.jl")
include("sparse.jl")
include("triplets.jl")
include("sparse_ops.jl")
include("sparse_ad.jl")
include("jacobians.jl")
include("linear.jl")
include("krylov.jl")
include("arrays.jl")
include("indexing.jl")
include("optim.jl")
include("implicit.jl")
include("fem.jl")
include("fem_topology.jl")
include("fem_ad.jl")
include("tiles.jl")
include("volume.jl")
include("volume_topology.jl")
include("volume_ad.jl")
include("texture.jl")
include("texture_sample.jl")
include("texture_ad.jl")
include("kernels.jl")
include("particle_ad.jl")

end # module JWarp
