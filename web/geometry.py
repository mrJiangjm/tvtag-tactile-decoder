"""Voxel-based two-part geometry adapted from the original fab2.py workflow."""

import cv2
import numpy as np
import trimesh


def _add_dots(voxels, centers, mask, surface, radius, cylinder_layers):
    width, height, depth = voxels.shape
    cap_start = surface + cylinder_layers
    offsets = [
        (dx, dy)
        for dx in range(-radius, radius + 1)
        for dy in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    ]
    count = 0
    for x0, y0 in centers:
        if not mask[y0, x0]:
            continue
        count += 1
        for dx, dy in offsets:
            x, y = x0 + dx, y0 + dy
            if 0 <= x < width and 0 <= y < height:
                voxels[x, y, surface:cap_start] = True
        for dz in range(radius + 1):
            z = cap_start + dz
            if z >= depth:
                break
            for dx, dy in offsets:
                x, y = x0 + dx, y0 + dy
                if (
                    dx * dx + dy * dy + dz * dz <= radius * radius
                    and 0 <= x < width
                    and 0 <= y < height
                ):
                    voxels[x, y, z] = True
    return count


def _mesh(voxels, pitch, base_offset=0.0):
    result = trimesh.voxel.ops.matrix_to_marching_cubes(voxels, pitch=pitch)
    width, height, _ = voxels.shape
    # Both parts share XY center and assembly coordinates; base bottom is Z=0.
    result.apply_translation(
        (-(width - 1) * pitch / 2, -(height - 1) * pitch / 2, pitch / 2 + base_offset)
    )
    return result


def build_parts(
    marker, centers, *, pitch, base_th, raise_h, dot_r_mm, dot_h_mm, clearance_mm, output_dir
):
    height, width = marker.shape

    def layers(mm):
        return max(1, int(np.round(mm / pitch)))

    base = layers(base_th)
    relief = layers(raise_h)
    cylinder = layers(dot_h_mm)
    radius = layers(dot_r_mm)
    z_count = base + relief + cylinder + radius + 1
    if width * height * z_count > 30_000_000:
        raise ValueError(
            "Mesh exceeds the 30-million-voxel limit; lower mesh resolution or thickness"
        )
    if not (
        (centers >= 0).all() and (centers[:, 0] < width).all() and (centers[:, 1] < height).all()
    ):
        raise ValueError("A tactile dot lies outside the plate")
    white = marker == 255
    black = (~white).astype(np.uint8)
    erosion = int(np.round(clearance_mm / pitch))
    if erosion:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion + 1, 2 * erosion + 1))
        black = cv2.erode(black, kernel)
    black = black.astype(bool)

    voxels = np.zeros((width, height, z_count), dtype=bool)
    voxels[:, :, :base] = True
    xs, ys = np.where(white.T)
    voxels[xs, ys, base : base + relief] = True
    white_count = _add_dots(voxels, centers, white, base + relief, radius, cylinder)
    white_mesh = _mesh(voxels, pitch)
    white_mesh.export(output_dir / "white.stl")
    del voxels

    voxels = np.zeros((width, height, relief + cylinder + radius + 1), dtype=bool)
    xs, ys = np.where(black.T)
    voxels[xs, ys, :relief] = True
    black_count = _add_dots(voxels, centers, black, relief, radius, cylinder)
    if white_count + black_count != len(centers):
        raise ValueError("Clearance removes dot centers; reduce clearance or increase spacing")
    black_mesh = _mesh(voxels, pitch, base * pitch)
    black_mesh.export(output_dir / "black.stl")
    return {
        "white_dots": white_count,
        "black_dots": black_count,
        "white_faces": len(white_mesh.faces),
        "black_faces": len(black_mesh.faces),
        "white_watertight": bool(white_mesh.is_watertight),
        "black_watertight": bool(black_mesh.is_watertight),
        "effective_base_mm": base * pitch,
        "effective_relief_mm": relief * pitch,
        "effective_dot_radius_mm": radius * pitch,
        "effective_cylinder_mm": cylinder * pitch,
        "effective_clearance_mm": erosion * pitch,
    }
