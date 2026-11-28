"""Runs inside Blender (bundled Python only, imports nothing from plan_your_dreams).

    blender -b --factory-startup --python-exit-code 1 -P scene_script.py -- <job.json>

job.json: {"scene": ".../build/scene.json", "blend": ".../build/scene.blend", "out": ".../passes",
           "shots": [ids] or null, "gpu": false, "samples": 32, "passes": ["clay", "id", "id_glass", "depth", "normal"]}

Instantiates the meshes, materials, lights and cameras that scene.json describes (no geometry decisions here),
saves the .blend, then renders each shot's passes into <out>/<shot>/. Door leaves depend on the shot, so they are
created and removed per shot. Data passes are emission-only Cycles renders with the Raw view transform at one
sample per pixel, so the pixel values are the data (ID bytes, 16-bit distance, normals) and not a tone-mapped look.
"""

import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
scene_data = json.load(open(job["scene"], encoding="utf-8"))
OUT = job["out"]
sc = bpy.context.scene
t_start = time.time()


for _ob in list(bpy.data.objects):  # --factory-startup loads the default cube, light and camera: start empty
    bpy.data.objects.remove(_ob, do_unlink=True)


def log(*a):
    print("[build]", *a, flush=True)


def id_color(key):
    """the contract's code: 5 bits per channel, centred in each 8-wide bucket."""
    return ((key % 32) * 8 + 4) / 255, (((key // 32) % 32) * 8 + 4) / 255, (((key // 1024) % 32) * 8 + 4) / 255


# ---- materials -------------------------------------------------------------------------------------------------------
_mats = {}


def clay_material(color, glass):
    k = (tuple(round(c, 3) for c in color), glass)
    if k in _mats:
        return _mats[k]
    m = bpy.data.materials.new("glass" if glass else "clay")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if glass:  # mostly transparent with a little gloss: daylight and shadows pass, the pane still reads as glass
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        gl = nt.nodes.new("ShaderNodeBsdfGlossy")
        gl.inputs["Roughness"].default_value = 0.05
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 0.04
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(gl.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    else:
        bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
        # the contract's colours are what a person would call the colour: sRGB, so convert to linear
        bsdf.inputs["Color"].default_value = [c ** 2.2 for c in color] + [1.0]
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    _mats[k] = m
    return m


def data_material(name, build):
    """an emission material whose colour comes from build(nodetree) -> socket."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(build(nt), em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _id_socket(nt):
    return nt.nodes.new("ShaderNodeObjectInfo").outputs["Color"]


def _normal_socket(nt):  # world-space normal, (n + 1) / 2
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    ma = nt.nodes.new("ShaderNodeVectorMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = (0.5, 0.5, 0.5)
    ma.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], ma.inputs[0])
    return ma.outputs["Vector"]


def make_depth_material():
    holder = {}

    def build(nt):  # 1 at the lens end of the range, 0 at the far end: (far - d) / (far - near), clamped
        cd = nt.nodes.new("ShaderNodeCameraData")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        nt.links.new(cd.outputs["View Distance"], mr.inputs["Value"])
        holder["map"] = mr
        return mr.outputs["Result"]

    m = data_material("depth", build)
    return m, holder["map"]


# ---- the scene -------------------------------------------------------------------------------------------------------
def new_mesh_object(name, piece, key, glass):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in piece["v"]], [], [tuple(f) for f in piece["f"]])
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(clay_material(piece["color"], glass))
    ob.color = (*id_color(key), 1.0)
    ob["key"] = key
    ob["glass"] = glass
    return ob


collection = bpy.data.collections.new("scene")
sc.collection.children.link(collection)
leaf_collection = bpy.data.collections.new("leaves")
sc.collection.children.link(leaf_collection)
glass_objects = []
all_objects = []

for o in scene_data["objects"]:
    for i, p in enumerate(o["pieces"]):
        ob = new_mesh_object(f"{o['name']}#{i}", p, o["key"], o["glass"] or p["glass"])
        collection.objects.link(ob)
        all_objects.append(ob)
        if ob["glass"]:
            glass_objects.append(ob)
log(f"{len(all_objects)} mesh objects from {len(scene_data['objects'])} scene objects")


def set_leaves(shot):
    for ob in list(leaf_collection.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for o in shot["leaves"]:
        for i, p in enumerate(o["pieces"]):
            leaf_collection.objects.link(new_mesh_object(f"{o['name']}#{i}", p, o["key"], False))


# ---- lights, sky -----------------------------------------------------------------------------------------------------
for i, l in enumerate(scene_data["lights"]):
    data = bpy.data.lights.new(f"fill{i}", "AREA")
    data.energy, data.size = l["energy"], l["size"]
    ob = bpy.data.objects.new(f"fill{i}", data)
    ob.location = l["pos"]
    ob.visible_camera = False
    collection.objects.link(ob)

sun = scene_data["sun"]
sdata = bpy.data.lights.new("sun", "SUN")
sdata.energy, sdata.angle = sun["strength"], math.radians(3.0)
sob = bpy.data.objects.new("sun", sdata)
h, e = math.radians(sun["heading"]), math.radians(sun["elevation"])
toward_sun = Vector((math.cos(h) * math.cos(e), math.sin(h) * math.cos(e), math.sin(e)))
sob.rotation_euler = (-toward_sun).to_track_quat("-Z", "Y").to_euler()
collection.objects.link(sob)

world = bpy.data.worlds.new("sky")
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
bg = wn["Background"]
sky = wn.new("ShaderNodeTexSky")
for sky_type in ("SINGLE_SCATTERING", "NISHITA"):  # renamed in Blender 5.0
    try:
        sky.sky_type = sky_type
        break
    except TypeError:
        continue
sky.sun_disc = False  # the sun is its own lamp
sky.sun_elevation = math.radians(sun["elevation"])
sky.sun_rotation = math.pi / 2 - h  # Blender's sky: 0 = north (+Y), clockwise
sky.altitude = 0.0
wl.new(sky.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 0.6
sc.world = world
WORLD_STRENGTH = bg.inputs["Strength"].default_value

# ---- render settings -------------------------------------------------------------------------------------------------
sc.render.engine = "CYCLES"
cy = sc.cycles
cy.device = "CPU"
if job.get("gpu"):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                cy.device = "GPU"
                break
        except Exception:
            continue
cy.samples = int(job["samples"])
cy.use_adaptive_sampling = True
cy.use_denoising = True
try:
    cy.denoiser = "OPENIMAGEDENOISE"
except Exception:
    pass
cy.max_bounces = 5
cy.diffuse_bounces = 4
cy.glossy_bounces = 2
cy.transmission_bounces = 4
cy.transparent_max_bounces = 8
cy.sample_clamp_indirect = 6.0
cy.caustics_reflective = cy.caustics_refractive = False
sc.render.use_persistent_data = True
sc.render.film_transparent = False
sc.render.image_settings.file_format = "PNG"
sc.render.dither_intensity = 0.0
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "AgX"
try:
    sc.view_settings.look = "None"
except TypeError:  # the look names differ between Blender versions
    pass
sc.view_settings.exposure = float(job.get("exposure", 0.0))
BASE_VIEW = (sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure)

ID_MAT = data_material("id", _id_socket)
NORMAL_MAT = data_material("normal", _normal_socket)
DEPTH_MAT, DEPTH_MAP = make_depth_material()

os.makedirs(os.path.dirname(job["blend"]), exist_ok=True)


def make_camera(sid, cam):
    data = bpy.data.cameras.new(sid)
    data.lens, data.sensor_width, data.sensor_fit = cam["lens"], cam["sensor_mm"], "HORIZONTAL"
    data.clip_start, data.clip_end = 0.02, 2000.0
    ob = bpy.data.objects.new(sid, data)
    ob.location = (cam["at"][0], cam["at"][1], cam["z"])
    # looks down -Z by default; 90 degrees about X looks along +Y (heading 90), pitch tilts up, yaw turns to the heading
    ob.rotation_euler = (math.radians(90 + cam["pitch"]), 0, math.radians(cam["heading"] - 90))
    collection.objects.link(ob)
    return ob


cameras = {sid: make_camera(sid, s["camera"]) for sid, s in scene_data["shots"].items()}
first = next(iter(scene_data["shots"].values()))
set_leaves(first)
bpy.context.preferences.filepaths.save_version = 0  # no scene.blend1 next to the scene
bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)
log(f"scene built and saved in {time.time() - t_start:.1f}s")


# ---- passes ----------------------------------------------------------------------------------------------------------
def render_to(path, depth="8", mode="RGB"):
    sc.render.image_settings.color_mode, sc.render.image_settings.color_depth = mode, depth
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def set_look(name):
    try:
        sc.view_settings.look = name
    except TypeError:
        pass


def data_mode(on, samples=1):
    """on: emission-only, Raw, one sample, no denoise, no blur: pixel values are data. off: back to the clay look."""
    if on:
        sc.view_settings.view_transform, sc.view_settings.exposure = "Raw", 0.0
        set_look("None")
        cy.samples, cy.use_denoising, cy.use_adaptive_sampling = samples, False, False
        cy.filter_width = 0.01
        bg.inputs["Strength"].default_value = 0.0
    else:
        sc.view_settings.view_transform, sc.view_settings.exposure = BASE_VIEW[0], BASE_VIEW[2]
        set_look(BASE_VIEW[1])
        cy.samples, cy.use_denoising, cy.use_adaptive_sampling = int(job["samples"]), True, True
        cy.filter_width = 1.5
        bg.inputs["Strength"].default_value = WORLD_STRENGTH


want = set(job.get("passes", ["clay", "id", "id_glass", "depth", "normal"]))
view_layer = bpy.context.view_layer
ids = job["shots"] or list(scene_data["shots"])
for sid in ids:
    t0 = time.time()
    shot = scene_data["shots"][sid]
    d = os.path.join(OUT, sid)
    os.makedirs(d, exist_ok=True)
    sc.camera = cameras[sid]
    sc.render.resolution_x, sc.render.resolution_y = shot["resolution"]
    set_leaves(shot)
    DEPTH_MAP.inputs["From Min"].default_value = shot["near"]
    DEPTH_MAP.inputs["From Max"].default_value = shot["far"]
    times = {}

    def timed(name, fn):
        t = time.time()
        fn()
        times[name] = round(time.time() - t, 1)

    data_mode(False)
    if "clay" in want:
        timed("clay", lambda: render_to(os.path.join(d, "clay.png")))
    data_mode(True)
    view_layer.material_override = ID_MAT
    for g in glass_objects:
        g.hide_render = True
    if "id" in want:
        timed("id", lambda: render_to(os.path.join(d, "id.png")))
    if "depth" in want or "normal" in want:
        view_layer.material_override = DEPTH_MAT
        if "depth" in want:
            timed("depth", lambda: render_to(os.path.join(d, "depth.png"), depth="16", mode="BW"))
        view_layer.material_override = NORMAL_MAT
        if "normal" in want:
            timed("normal", lambda: render_to(os.path.join(d, "normal.png")))
    for g in glass_objects:
        g.hide_render = False
    view_layer.material_override = ID_MAT
    if "id_glass" in want:
        timed("id_glass", lambda: render_to(os.path.join(d, "id_glass.png")))
    view_layer.material_override = None
    data_mode(False)
    log(f"shot {sid}: {time.time() - t0:.1f}s {times}")

log(f"done in {time.time() - t_start:.1f}s")
