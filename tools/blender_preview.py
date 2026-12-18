"""Render a BVH as two strips of frames from two views 90 degrees apart, to eyeball a take.

blender -b --factory-startup --python tools/blender_preview.py -- take.bvh out.png [frames]

Armatures don't render, so each bone gets a tapered stick parented to it
(left side blue, right side red, center grey) and the Workbench engine draws
them: fast, no lights needed.
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
bvh, out = Path(argv[0]), Path(argv[1])
count = int(argv[2]) if len(argv) > 2 else 8

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(filepath=str(bvh), axis_forward="-Z", axis_up="Y", update_scene_fps=True,
                        update_scene_duration=True)
arm = bpy.context.selected_objects[0]
scene = bpy.context.scene


def material(name, rgb):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    return m


mats = {"l": material("left", (0.2, 0.45, 0.95)), "r": material("right", (0.95, 0.3, 0.25)),
        "c": material("center", (0.75, 0.75, 0.75))}

for bone in arm.data.bones:
    length = bone.length
    if length < 1e-4:
        continue
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.035 * min(1, length * 4) + 0.01, radius2=0.012,
                                    depth=length, location=(0, length / 2, 0), rotation=(-math.pi / 2, 0, 0))
    stick = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True)
    n = bone.name.lower()
    side = "r" if n.endswith(("_r", ".r", "right")) or n.startswith("right") else \
        "l" if n.endswith(("_l", ".l", "left")) or n.startswith("left") else "c"
    stick.data.materials.append(mats[side])
    stick.parent, stick.parent_type, stick.parent_bone = arm, "BONE", bone.name
    # Bone parenting puts the child at the bone's tail; pull it back to the head.
    stick.location = (0, -length, 0)

bpy.ops.mesh.primitive_plane_add(size=40)
bpy.context.object.data.materials.append(material("floor", (0.18, 0.18, 0.2)))

scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = True
scene.render.resolution_x, scene.render.resolution_y = 360, 480
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("w")
scene.world.color = (0.05, 0.05, 0.06)

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 35
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

root = arm.pose.bones[0]
start, end = (int(round(v)) for v in arm.animation_data.action.frame_range)
frames = [round(start + (end - start) * i / max(count - 1, 1)) for i in range(count)]
tiles = []
for view, offset in (("a", Vector((0, -4.2, 0))), ("b", Vector((4.2, 0, 0)))):
    for f in frames:
        scene.frame_set(f)
        hips = arm.matrix_world @ root.head
        cam.location = Vector((hips.x, hips.y, 1.0)) + offset
        direction = Vector((hips.x, hips.y, 0.9)) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        path = out.with_name(f"{out.stem}_{view}_{f:04d}.png")
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        tiles.append(path)

# Stitch into one sheet: view a on the bottom row, view b on top.
sheet = bpy.data.images.new("sheet", 360 * count, 480 * 2)
px = [0.0] * (360 * count * 480 * 2 * 4)
for i, path in enumerate(tiles):
    img = bpy.data.images.load(str(path))
    src = list(img.pixels)
    row, col = (1 - i // count), i % count
    for y in range(480):
        dst = ((row * 480 + y) * 360 * count + col * 360) * 4
        px[dst:dst + 360 * 4] = src[y * 360 * 4:(y + 1) * 360 * 4]
    path.unlink()
sheet.pixels = px
sheet.filepath_raw = str(out)
sheet.file_format = "PNG"
sheet.save()
print("PREVIEW", out, "frames", frames, "fps", scene.render.fps)
