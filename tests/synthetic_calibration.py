"""Prove tools/calibrate.py on rendered footage, where the right answer is known.

    .venv/bin/python tests/synthetic_calibration.py [--out DIR] [--reuse]

Blender renders the real board file being carried around a room, seen by a landscape
webcam and two upright phones at known places. Made as unhelpful as real life: the
board is bowed, the lenses distort, the optical centers are off, the pictures are noisy,
and the cameras are out of sync by up to half a frame. Then tools/calibrate.py runs on
the videos, and body-height points around the room are placed using its answer.

PASS means: points land within 10 mm and distances are right within 1%,
the floor is level within 1 degree and its height is right within 15 mm.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FPS = 6  # what calibrate.py samples at; the times of the frames are what matters
# name: position, look-at, (width, height), horizontal field of view, k1, optical center offset px, late by seconds
CAMERAS = {
    "phone2": ((2.3, -1.5, 1.15), (0, 0.2, 0.95), (1080, 1920), 48, 0.06, (9, -7), 0.012),
    "s24": ((-2.4, -1.2, 1.05), (0, 0.2, 0.95), (1080, 1920), 50, 0.04, (-6, 11), -0.015),
    "webcam": ((0.1, -2.9, 1.3), (0, 0.2, 0.9), (1920, 1080), 70, -0.05, (12, 8), 0.0),
}
SEGMENT, HOLD = 1.6, 1.0  # seconds per board pose, of which held
BOARD_W, BOARD_H = 0.9144, 0.6096


def poses():
    """Board poses: center, heading (deg, 0 faces -Y), lean back, roll."""
    import random
    rnd = random.Random(4)
    out = []
    for i in range(24):
        heading = rnd.choice([-38, 38, 0, -30, 30]) + rnd.uniform(-10, 10)
        out.append((rnd.uniform(-0.8, 0.8), rnd.uniform(-0.6, 0.9), rnd.uniform(0.7, 1.6), heading,
                    rnd.uniform(-25, 25), rnd.uniform(-25, 25)))
    for x, y, heading in ((-0.7, 0.0, -30), (0.7, 0.1, 30), (0.0, 1.0, 25), (0.3, -0.5, -25)):  # floor touches
        lean = 18
        out.append((x, y, BOARD_H / 2 * math.cos(math.radians(lean)), heading, lean, 0))
        out.append(out[-1])
    return out


def pose_at(t):
    ps = poses()
    t = min(max(t, 0), len(ps) * SEGMENT - 1e-6)
    i, f = int(t // SEGMENT), (t % SEGMENT)
    k = max(0, (f - HOLD) / (SEGMENT - HOLD))
    k = k * k * (3 - 2 * k)
    a, b = ps[i], ps[min(i + 1, len(ps) - 1)]
    # Nobody holds perfectly still: 2 mm of sway.
    sway = 0.002 * math.sin(t * 5)
    v = [p + (q - p) * k for p, q in zip(a, b)]
    return (v[0] + sway, *v[1:])


def render(out: Path, name: str):
    """Runs inside Blender."""
    import bpy
    from mathutils import Euler, Matrix, Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    pos, look, (w, h), hfov, _, _, late = CAMERAS[name]

    def material(color, image=None):
        m = bpy.data.materials.new("m")
        m.use_nodes = True
        bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Roughness"].default_value = 0.7
        if image:
            tex = m.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(image)
            m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (*color, 1)
        return m

    for loc, rot, color in (((0, 0, 0), (0, 0, 0), (0.45, 0.42, 0.38)), ((0, 3.2, 1.5), (90, 0, 0), (0.7, 0.68, 0.64)),
                            ((-3.2, 0, 1.5), (90, 0, 90), (0.6, 0.6, 0.6)), ((3.2, 0, 1.5), (90, 0, 90), (0.5, 0.52, 0.55))):
        bpy.ops.mesh.primitive_plane_add(size=6.4, location=loc, rotation=[math.radians(r) for r in rot])
        bpy.context.object.data.materials.append(material(color))
    # The board: a grid with its picture on it, bowed 3 mm.
    n = 16
    verts = [((i / n - .5) * BOARD_W, 0.003 * math.sin(math.pi * i / n), (j / n - .5) * BOARD_H)
             for j in range(n + 1) for i in range(n + 1)]
    faces = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
             for j in range(n) for i in range(n)]
    mesh = bpy.data.meshes.new("board")
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new()
    for loop in mesh.loops:
        v = mesh.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = (v.x / BOARD_W + .5, v.z / BOARD_H + .5)
    board = bpy.data.objects.new("board", mesh)
    scene.collection.objects.link(board)
    mesh.materials.append(material(None, str(out / "board.png")))
    for loc, power in (((-1.5, -1, 2.6), 60), ((1.5, 1, 2.6), 60), ((0, -2, 2.6), 40)):
        light = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA"))
        light.data.energy, light.data.size, light.location = power, 1.2, loc
        scene.collection.objects.link(light)
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    scene.collection.objects.link(cam)
    cam.location = pos
    cam.rotation_euler = (Vector(look) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    # Rendered wider than the final picture, so the lens distortion added later has pixels to pull in.
    cam.data.sensor_fit, cam.data.angle = "HORIZONTAL", 2 * math.atan(1.15 * math.tan(math.radians(hfov) / 2))
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = round(w * 1.15), round(h * 1.15)
    scene.render.engine = next(e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items_static
                               if "EEVEE" in e.identifier) if hasattr(
        bpy.types.RenderSettings.bl_rna.properties["engine"], "enum_items_static") else "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 95
    for k in range(int(len(poses()) * SEGMENT * FPS)):
        x, y, z, heading, lean, roll = pose_at(k / FPS + late)
        board.matrix_world = (Matrix.Translation((x, y, z)) @ Euler((0, 0, math.radians(heading))).to_matrix().to_4x4()
                              @ Euler((math.radians(-lean), math.radians(roll), 0)).to_matrix().to_4x4())
        scene.render.filepath = str(out / "frames" / name / f"{k:04d}.jpg")
        bpy.ops.render.render(write_still=True)


def true_camera(name):
    import numpy as np
    _, _, (w, h), hfov, k1, (dx, dy), _ = CAMERAS[name]
    f = w / 2 / math.tan(math.radians(hfov) / 2)
    return np.array([[f, 0, w / 2 + dx], [0, f, h / 2 + dy], [0, 0, 1]]), np.array([k1, 0, 0, 0, 0.0])


def make_video(out: Path, name: str):
    """Bend the clean render through the camera's lens, add noise, encode."""
    import cv2
    import numpy as np
    w, h = CAMERAS[name][2]
    K, D = true_camera(name)
    frames = sorted((out / "frames" / name).glob("*.jpg"))
    rh, rw = cv2.imread(str(frames[0])).shape[:2]
    Kr = np.array([[K[0, 0], 0, rw / 2], [0, K[0, 0], rh / 2], [0, 0, 1]])
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float64)
    src = cv2.undistortPoints(grid, K, D, P=Kr).reshape(h, w, 2).astype(np.float32)
    (out / "take" / "videos").mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                           str(out / "take" / "videos" / f"{name}.mp4")], stdin=subprocess.PIPE)
    noise = np.random.default_rng(1).normal(0, 5, (h, w, 3)).astype(np.int16)
    for i, f in enumerate(frames):
        img = cv2.remap(cv2.imread(str(f)), src[..., 0], src[..., 1], cv2.INTER_LINEAR)
        img = np.clip(img + np.roll(noise, (i * 37, i * 91), (0, 1)), 0, 255).astype(np.uint8)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()


def check(out: Path) -> bool:
    import cv2
    import numpy as np
    import tomllib
    calib = tomllib.loads((out / "take" / "Calib.toml").read_text())
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-0.7, 0.7, 300), rng.uniform(-0.5, 0.9, 300), rng.uniform(0, 1.8, 300)])
    seen, got_P = [], []
    for name in CAMERAS:
        pos, look = np.array(CAMERAS[name][0]), np.array(CAMERAS[name][1])
        ahead = (look - pos) / np.linalg.norm(look - pos)
        right = np.cross(ahead, [0, 0, 1])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(ahead, right), ahead])
        K, D = true_camera(name)
        px = cv2.projectPoints(pts, cv2.Rodrigues(R)[0], -R @ pos, K, D)[0].reshape(-1, 2)
        c = calib[name]
        seen.append(cv2.undistortPoints(px.reshape(-1, 1, 2), np.array(c["matrix"]), np.array(c["distortions"])).reshape(-1, 2))
        got_P.append(np.column_stack([cv2.Rodrigues(np.array(c["rotation"]))[0], c["translation"]]))
    got = []
    for i in range(len(pts)):
        A = np.concatenate([[s[i, 0] * P[2] - P[0], s[i, 1] * P[2] - P[1]] for s, P in zip(seen, got_P)])
        X = np.linalg.svd(A)[2][-1]
        got.append(X[:3] / X[3])
    got = np.array(got)
    ca, cb = got.mean(0), pts.mean(0)
    u, s, vt = np.linalg.svd((got - ca).T @ (pts - cb))
    R = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    err = np.linalg.norm((got - ca) @ R.T + cb - pts, axis=1) * 1000
    result = {
        "point_error_mm_median": round(float(np.median(err)), 2),
        "point_error_mm_worst": round(float(err.max()), 2),
        "size_error_percent": round(100 * (float(np.sqrt(((got - ca) ** 2).sum() / ((pts - cb) ** 2).sum())) - 1), 3),
        "floor_tilt_deg": round(math.degrees(math.acos(min(1, R[2, 2]))), 3),
        "floor_height_error_mm": round(float((got[:, 2] - pts[:, 2]).mean()) * 1000, 2),
    }
    ok = (result["point_error_mm_median"] < 10 and abs(result["size_error_percent"]) < 1
          and result["floor_tilt_deg"] < 1 and abs(result["floor_height_error_mm"]) < 15)
    print("against the truth:", json.dumps(result, indent=2))
    print("PASS" if ok else "FAIL")
    return ok


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("/tmp/mocap_synthetic"))
    ap.add_argument("--reuse", action="store_true", help="keep the rendered videos, only calibrate and check")
    args = ap.parse_args()
    if not args.reuse:
        import cv2
        args.out.mkdir(parents=True, exist_ok=True)
        page = cv2.imread(str(ROOT / "calibration_boards" / "charuco_poster24x36_111mm.png"))
        cv2.imwrite(str(args.out / "board.png"), cv2.resize(page, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))
        runs = [subprocess.Popen(["blender", "-b", "--factory-startup", "-P", __file__, "--", "render", str(args.out), n],
                                 stdout=open(args.out / f"{n}.log", "w"), stderr=subprocess.STDOUT) for n in CAMERAS]
        if any(r.wait() for r in runs):
            print("Blender failed, see", args.out)
            return 1
        for n in CAMERAS:
            make_video(args.out, n)
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "calibrate.py"), str(args.out / "take")])
    return 0 if r.returncode == 0 and check(args.out) else 1


if __name__ == "__main__":
    if "render" in sys.argv:
        i = sys.argv.index("render")
        render(Path(sys.argv[i + 1]), sys.argv[i + 2])
    else:
        sys.exit(main())
