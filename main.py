import serial
import moderngl
import time
import trimesh
import threading
import moderngl_window as glw
import numpy as np
from scenes.temporary_scene import load_temp_scene
from pynput import keyboard
from pathlib import Path

USE_SERIAL = True

if USE_SERIAL:
    ser = serial.Serial('/dev/cu.usbmodem1101', 115200, timeout=0.05)

SCENE_FILENAME = "scenes/suzanne.glb"
LIGHT_MAX = 10
# BOX_CENTER = np.array([0.278, 0.2, 0.2744], dtype=np.float32) # TODO calculate from scene file
BOX_CENTER = np.array([-11.5, 0, 4], dtype=np.float32) # TODO calculate from scene file

pressed_keys = set()

imu_data = None
imu_lock = threading.Lock()
stop_event = threading.Event()

# read serial input data, do it with a separate thread
def read_data():
    global imu_data

    while not stop_event.is_set():
        try:
            line = ser.readline().decode('UTF-8', errors='ignore').strip()
            if line:
                yaw = float(line.split('y')[1].split('p')[0])
                pitch = float(line.split('p')[1].split('r')[0])
                roll = float(line.split('r')[1])

                with imu_lock:
                    imu_data = (yaw, pitch, roll)
        except (ValueError, IndexError) as e:
            continue # ignore bad lines at startup
        except serial.SerialException as e:
            print(f"Serial error: {e}")
            break


def get_camera_direction(yaw, pitch, roll):
    # do some math to take the yaw, pitch, roll and return camera direction vector
    # TODO make this face in a fed in initial camera_direction 

    yaw = np.radians(yaw)
    pitch = np.radians(pitch)

    x = np.sin(yaw) * np.cos(pitch)
    y = -np.cos(yaw) * np.cos(pitch)
    z = np.sin(pitch)

    return np.array([x, y, z], dtype=np.float32) 

def load_mesh(filename):
    scene = trimesh.load_scene(filename, process=False, merge_primitives=True) # TODO find exactly what this does

    triangles = []
    graph = scene.graph.transforms

    rotation = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])

    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]

        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform) # TODO figure out what this does

        # rotate by 90 degrees around x axis
        mesh.apply_transform(rotation)

        # TODO still figure out what this does
        parent = graph.parents[node]
        props = graph.edge_data[(parent, node)].get("metadata", {})

        mat = mesh.visual.material
        color = mat.main_color[:3] / 255.0

        emission = mat.emissiveFactor

        if emission is None:
            emission = np.zeros(3)

        emission = emission * props.get("emission_strength", 1.0)

        for i, face in enumerate(mesh.faces):
            triangles.append({
                "positions": mesh.vertices[face],
                "normal": mesh.face_normals[i],
                "color": color,
                "emission": emission,
                "reflectivity": props.get("reflectivity", 0.0),
                "transparency": props.get("transparency", 0.0),
                "ior": props.get("ior", 1.0),
                "light_id": node
            })

        print(node, dict(props))
        print("transparency:", props.get("transparency"), "reflectivity:", props.get("reflectivity"), "ior:", props.get("ior"))

    return triangles

def create_triangle_texture(scene, ctx, triangle_count):
    # 7 vec4 slots per triangle, but they only use first 3 components of each vec4:
    # 0-2: positions
    # 3: normal
    # 4: color
    # 5: emission
    # 6: reflectivity, transparency, ior, padding

    gpu_data = np.zeros((triangle_count, 7, 4), dtype=np.float32)

    for i, tri in enumerate(scene):
        gpu_data[i, 0:3, 0:3] = np.asarray(tri["positions"], dtype=np.float32)
        gpu_data[i, 3, 0:3] = tri["normal"]
        gpu_data[i, 4, 0:3] = tri["color"]
        gpu_data[i, 5, 0:3] = tri["emission"]
        gpu_data[i, 6, 0] = tri.get("reflectivity", 0.0)
        gpu_data[i, 6, 1] = tri.get("transparency", 0.0)
        gpu_data[i, 6, 2] = tri.get("ior", 1.0)
        
    tex = ctx.texture((7, triangle_count), 4, gpu_data.tobytes(), dtype="f4")
    return tex

def group_lights(scene):
    groups = {}

    # aggregate triangles by light_id into groups so we can find centroid of each group
    for i, tri in enumerate(scene):
        if not np.any(tri["emission"] > 0.0):
            continue
        light_id = tri.get("light_id", ("triangle", i))

        if light_id not in groups:
            groups[light_id] = []

        groups[light_id].append(tri)

    lights = []

    # generate one light per group
    for group in groups.values():
        centers = []
        areas = []
        emissions = []

        for tri in group:
            vertices = np.asarray(tri["positions"])

            e1 = vertices[1] - vertices[0]
            e2 = vertices[2] - vertices[0]

            area = 0.5 * np.linalg.norm(np.cross(e1, e2))

            centers.append(vertices.mean(axis=0))
            areas.append(area)
            emissions.append(tri["emission"])

        # if point light, skip and just use first triangle's center / emission
        if sum(areas) <= 0:
            continue 

        lights.append({
            "position": np.average(centers, weights=areas, axis=0),
            "emission": np.average(emissions, weights=areas, axis=0)
        })

    return lights

def load_scene(filename, ctx):

    # load blender file with trimesh
    scene = load_mesh(filename)
    
    # temporarily, load hardcoded scene from temporary_scene.py
    # scene = load_temp_scene()

    # program 
    program = ctx.program(
    vertex_shader=Path("shaders/vertex.glsl").read_text(encoding="utf-8"), 
    fragment_shader=Path("shaders/fragment.glsl").read_text(encoding="utf-8")
    )
    
    # find and upload light centroids in the scene
    lights = group_lights(scene)

    light_positions = np.zeros((LIGHT_MAX, 3), dtype="f4")
    light_emissions = np.zeros((LIGHT_MAX, 3), dtype="f4")

    for i, light in enumerate(lights):
        light_positions[i] = light["position"]
        light_emissions[i] = light["emission"]

    program["light_count"].value = len(lights)
    program["light_positions"].write(light_positions.tobytes())
    program["light_emissions"].write(light_emissions.tobytes())

    # create triangle texture
    tri_tex = create_triangle_texture(scene, ctx, len(scene))
    tri_tex.use(location=0)
    program["tri_tex"].value = 0
    program["tri_count"].value = len(scene)

    # draw fullscreen quad for vertex shader
    quad_vertices = np.array([-1.0, -1.0, 1.0, -1.0, -1.0,  1.0, -1.0, 1.0, 1.0, -1.0, 1.0,  1.0,], dtype="f4")

    # upload vertex quad
    vbo = ctx.buffer(quad_vertices.tobytes())

    # attach to vertex array 
    vao = ctx.vertex_array(program, [(vbo, "2f", "in_vert")])

    return program, vao, vbo, tri_tex

# handle input if IMU not connected, can use keyboard to move camera around
def move_camera(pos, dt):
    # TODO make this work with camera direction vector but i dont feel like it
    speed = 1.5
    movement = speed * dt

    if 'w' in pressed_keys:
        pos[2] += movement
    if 's' in pressed_keys:
        pos[2] -= movement
    if 'a' in pressed_keys:
        pos[0] += movement
    if 'd' in pressed_keys:
        pos[0] -= movement
    if 'f' in pressed_keys:
        pos[1] += movement
    if 'r' in pressed_keys:
        pos[1] -= movement

    return pos

def on_press(key):
    try:
        pressed_keys.add(key.char.lower())
    except AttributeError:
        pass

def on_release(key):
    try:
        pressed_keys.discard(key.char.lower())
    except AttributeError:
        pass

if __name__ == '__main__':
    # open moderngl-window 
    window_cls = glw.get_local_window_cls('pyglet')
    window = window_cls(
        size=(512, 512), fullscreen=False, title='ModernGL Window',
        resizable=False, vsync=True, gl_version=(3, 3)
    )
    ctx = window.ctx
    glw.activate_context(window, ctx=ctx)

    # load scene
    program, vao, vbo, tri_tex = load_scene(SCENE_FILENAME, ctx)

    fb_width, fb_height = window.fbo.size

    ctx.viewport = (0, 0, fb_width, fb_height)

    program["iResolution"].value = (float(fb_width), float(fb_height), 1.0)

    ctx.disable(moderngl.DEPTH_TEST)

    # initialize keyboard listener (for moving camera around if IMU not connected)
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    # initialize camera state
    camera_position = BOX_CENTER
    camera_direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)    
    program['camera_position'].value = tuple(camera_position)
    program['camera_direction'].value = tuple(camera_direction)

    # start serial reading thread if IMU is connected
    if USE_SERIAL:
        serial_thread = threading.Thread(target=read_data, daemon=True)
        serial_thread.start()

    last_time = time.perf_counter()
    try:
        while not window.is_closing: 
            if USE_SERIAL:
                try:
                    with imu_lock:
                        latest_data = imu_data
                    
                    if latest_data is not None:
                        yaw, pitch, roll = latest_data
                        camera_direction = get_camera_direction(yaw, pitch, roll)
                except (ValueError, IndexError) as e:
                    continue
                    
            # calculate delta time for camera movement
            current_time = time.perf_counter()
            dt = current_time - last_time
            last_time = current_time

            # clamp
            dt = min(dt, 0.05)

            # update camera position
            camera_position = move_camera(camera_position, dt)

            window.clear(0.0, 0.0, 0.0, 1.0)

            # send new camera position and direction with a uniform 
            program['camera_position'].value = tuple(camera_position)
            program['camera_direction'].value = tuple(camera_direction)

            vao.render(mode=moderngl.TRIANGLES)

            print("Camera position:", camera_position, "direction:", camera_direction)

            window.swap_buffers()
    except KeyboardInterrupt:
        if USE_SERIAL:
            ser.close()
        window.close()
        tri_tex.release()
        vao.release()
        vbo.release()