"""Helpers for using the NeRF Synthetic Lego .blend scene.

The original Lego blend file contains both the assembled small Lego model and a
library of large template parts. The templates are visible mesh objects, so a
naive "all meshes" bbox/export renders or exports the wrong geometry. These
helpers keep only the small placed instances around the origin.
"""
from mathutils import Vector

INSTANCE_MAX_EXTENT = 3.5
INSTANCE_CENTER_LIMIT_XY = 2.5
INSTANCE_MIN_Z = -1.0
INSTANCE_MAX_Z = 2.0


def object_bbox(obj):
    bb_min = Vector((float("inf"),) * 3)
    bb_max = Vector((float("-inf"),) * 3)
    for corner in obj.bound_box:
        world_corner = obj.matrix_world @ Vector(corner)
        bb_min = Vector([min(a, b) for a, b in zip(bb_min, world_corner)])
        bb_max = Vector([max(a, b) for a, b in zip(bb_max, world_corner)])
    return bb_min, bb_max


def is_lego_instance(obj):
    if obj.type != "MESH" or obj.hide_render:
        return False
    bb_min, bb_max = object_bbox(obj)
    extent = max(bb_max - bb_min)
    center = (bb_min + bb_max) * 0.5
    return (
        extent <= INSTANCE_MAX_EXTENT
        and abs(center.x) <= INSTANCE_CENTER_LIMIT_XY
        and abs(center.y) <= INSTANCE_CENTER_LIMIT_XY
        and INSTANCE_MIN_Z <= center.z <= INSTANCE_MAX_Z
    )


def lego_instances(bpy):
    return [obj for obj in bpy.data.objects if is_lego_instance(obj)]


def hide_non_lego_meshes(bpy):
    kept = []
    skipped = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        keep = is_lego_instance(obj)
        obj.hide_render = not keep
        obj.hide_viewport = not keep
        if keep:
            kept.append(obj)
        else:
            skipped.append(obj)
    return kept, skipped


def scene_bbox(objects):
    bb_min = Vector((float("inf"),) * 3)
    bb_max = Vector((float("-inf"),) * 3)
    for obj in objects:
        obj_min, obj_max = object_bbox(obj)
        bb_min = Vector([min(a, b) for a, b in zip(bb_min, obj_min)])
        bb_max = Vector([max(a, b) for a, b in zip(bb_max, obj_max)])
    return bb_min, bb_max
