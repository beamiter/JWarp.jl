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
export JetSpace, JetSpace2, jet_type, jet_seed, jet_variable, jet_directional, jet_constant
export jet_value, jet_gradient, jet_hessian, quat_exp_map, perp, cross2, smoothstep
export NewtonResult, local_newton, project_level_set, newton_jvp, newton_vjp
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
export BVHRebuildWorkspace, HashGridWorkspace
export Mesh, MeshQueryRay, MeshQueryPoint, mesh_query_ray, mesh_query_ray_anyhit
export mesh_query_point, mesh_query_point_no_sign, mesh_query_aabb, mesh_query_sphere
export mesh_query_ray_count_intersections, mesh_query_furthest_point_no_sign, mesh_winding_number
export mesh_query_point_sign_parity, mesh_query_point_sign_normal, mesh_query_point_sign_winding_number
export mesh_eval_position, mesh_eval_velocity, mesh_eval_face_normal, mesh_get_bvh
export mesh_get_index, mesh_get_point, mesh_get_velocity, batch_mesh_rays!, batch_mesh_points!
export mesh_sdf, mesh_sdf_gradient, batch_mesh_distances!
export count_mesh_intersections!, mesh_intersections
export HashGrid, rebuild!, hash_grid_query, hash_grid_point_id, count_neighbors!
export Tape, record!, backward!, jvp, gradient, zero_grad!, reset!, tape_bytes, tape_view
export Adam, SGD, step!
export P1Space, P2Space, fem_dof_count, fem_cell_geometry, fem_boundary, fem_boundary_mask
export fem_node_position, fem_node_positions, fem_node_positions!
export fem_value, fem_value!, fem_gradient, fem_gradient!, fem_assemble, fem_assemble!, fem_dirichlet!
export BSRMatrix, bsr_from_triplets, bsr_nnz, bsr_diag, bsr_get_diag, bsr_transposed, bsr_mv!, bsr_scale!
export BSRAssemblyPlan, bsr_assemble!
export BSRBuffer, BSRTripletWorkspace, bsr_set_from_triplets!, bsr_capacity, bsr_compress
export bsr_set_transpose!
export BSRPatternWorkspace, bsr_copy, bsr_assign!
export bsr_block_index, bsr_row_index, bsr_axpy, bsr_axpy!, bsr_mm, bsr_mm!
export array_sum, array_sum!, array_inner, array_inner!, CGWorkspace, CGResult, cg!, jacobi_preconditioner
export KrylovResult, CRWorkspace, BiCGStabWorkspace, GMRESWorkspace, cr!, bicgstab!, gmres!, solve_spd!
export LinearOperator, KrylovSolve, with_nrhs, solve!, krylov_results, reset_stats!
export FSAI, fsai_update!, fsai_apply!
export lower_bound, array_scan!, sort_pairs!, segmented_sort_pairs!, runlength_encode!
export IndexPlan, IndexedArray, array_copy!, array_gather!, array_scatter_add!
export WarpRNG, rand_init, randu, randi, randf, sample_cdf, sample_triangle
export sample_unit_square, sample_unit_cube, sample_unit_ring, sample_unit_disk
export sample_unit_sphere_surface,
    sample_unit_sphere, sample_unit_hemisphere_surface, sample_unit_hemisphere
export tile_matmul!, tile_diag_add, tile_diag_add!
export tile_lu, tile_lu!, tile_ldlt, tile_ldlt!, tile_cholesky, tile_cholesky!
export tile_lu_solve, tile_lu_solve!, tile_ldlt_solve, tile_ldlt_solve!
export tile_cholesky_solve, tile_cholesky_solve!
export tile_lower_solve, tile_lower_solve!, tile_upper_solve, tile_upper_solve!
export Volume, VolumeInterpolation, VOLUME_CLOSEST, VOLUME_LINEAR, volume_voxel_count
export IndexVolume, volume_voxels, volume_field, volume_sample_index, volume_sample_grad_index
export volume_index_to_world, volume_index_to_world_dir, volume_world_to_index, volume_world_to_index_dir
export volume_lookup_index,
    volume_lookup, volume_store!, volume_sample, volume_sample_grad, volume_sample_world_grad
export volume_sample_world, batch_volume_sample!
export VolumeLookupPlan, VolumeStoreWorkspace, batch_volume_lookup!, batch_volume_store!, batch_volume_add!
export VolumeWorkspace, volume_capacity, volume_active_stats, volume_rebuild_info, volume_snapshot
export volume_voxels!, volume_tile_count, volume_tiles, volume_tiles!, volume_by_tiles
export VOLUME_REBUILD_SUCCESS, VOLUME_REBUILD_INVALID_INPUT, VOLUME_REBUILD_VOXEL_CAPACITY_EXCEEDED
export VOLUME_REBUILD_LEAF_CAPACITY_EXCEEDED, VOLUME_REBUILD_LOWER_CAPACITY_EXCEEDED
export VOLUME_REBUILD_UPPER_CAPACITY_EXCEEDED
export IsoSurfaceNets, surface_nets, surface_nets!
export IsoSurfaceMarchingCubes, marching_cubes, marching_cubes!
export IsoSurfaceWorkspace, surface_result
export SparseCellGrid, sparse_marching_cubes_from_cells, lipschitz_octree, sparse_marching_cubes
export Texture, Texture1D, Texture2D, Texture3D, TextureFilterMode, TextureAddressMode
export TEXTURE_CLOSEST, TEXTURE_LINEAR, TEXTURE_WRAP, TEXTURE_CLAMP, TEXTURE_MIRROR, TEXTURE_BORDER
export texture_copy!, texture_sample, texture_sample_grad, batch_texture_sample!
export launch!, integrate_particles!, batch_sphere_contacts!
export Launch, set_params!, set_param!

include("jets_math.jl")
include("math.jl")
include("random.jl")
include("rotations.jl")
include("factorizations.jl")
include("spatial.jl")
include("jets.jl")
include("tape.jl")
include("tape_views.jl")
include("runtime.jl")
include("atomic_views.jl")
include("launch.jl")
include("soa.jl")
include("geometry.jl")
include("triangles.jl")
include("intersections.jl")
include("bvh.jl")
include("bvh_groups.jl")
include("morton.jl")
include("mesh.jl")
include("mesh_winding.jl")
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
include("linear_operator.jl")
include("linear.jl")
include("krylov.jl")
include("solve_kernels.jl")
include("prepared_solve.jl")
include("arrays.jl")
include("array_copy.jl")
include("scan_workspace.jl")
include("sort_workspace.jl")
include("spatial_workspace.jl")
include("fsai_build.jl")
include("fsai_refit.jl")
include("fsai.jl")
include("fsai_apply.jl")
include("indexing.jl")
include("sparse_buffer.jl")
include("sparse_transpose.jl")
include("sparse_pattern.jl")
include("sparse_reblock.jl")
include("fsai_deferred.jl")
include("optim.jl")
include("implicit.jl")
include("fem.jl")
include("fem_topology.jl")
include("fem_ad.jl")
include("fem_quadratic.jl")
include("fem_quadratic_samples.jl")
include("tiles.jl")
include("tile_diagonal.jl")
include("tile_factors.jl")
include("tile_factor_ad.jl")
include("tile_solves.jl")
include("tile_solve_ad.jl")
include("tile_local.jl")
include("newton.jl")
include("volume.jl")
include("volume_topology.jl")
include("volume_ad.jl")
include("volume_transfer.jl")
include("volume_transfer_ad.jl")
include("volume_keys.jl")
include("volume_rebuild.jl")
include("volume_workspace.jl")
include("volume_live.jl")
include("volume_tiles.jl")
include("isosurface_topology.jl")
include("isosurface_cubes.jl")
include("isosurface.jl")
include("isosurface_workspace.jl")
include("isosurface_ad.jl")
include("isosurface_cell_grid.jl")
include("isosurface_sparse.jl")
include("isosurface_octree.jl")
include("isosurface_volume.jl")
include("texture.jl")
include("texture_sample.jl")
include("texture_ad.jl")
include("kernels.jl")
include("particle_ad.jl")

end # module JWarp
