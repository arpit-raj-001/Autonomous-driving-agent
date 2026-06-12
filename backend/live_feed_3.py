import carla
import pygame
import numpy as np
import random
import queue # We are bringing the queue magic here!

# 1. Initialize Pygame (Power of 2 Resolution!)
pygame.init()
clock = pygame.time.Clock()

# FIX 1: Use 512x512 so the older GPU doesn't shred the memory buffer
width, height = 512, 512  
display = pygame.display.set_mode((width * 2, height))
pygame.display.set_caption("CARLA: Live Semantic Feed (Stable)")

# 2. Connect to Simulator
print("Connecting to simulator...")
client = carla.Client('localhost', 2000)
client.set_timeout(120.0) 
world = client.get_world()

# --- THE MAP ENFORCER ---
current_map = world.get_map().name
if not current_map.endswith('Town02_Opt'):
    print(f"WARNING: Heavy map detected ({current_map}). Switching to Town02_Opt...")
    world = client.load_world('Town02_Opt')
else:
    print("Lightweight map confirmed!")

# --- SYNCHRONOUS MODE ---
settings = world.get_settings()
settings.synchronous_mode = True  
settings.fixed_delta_seconds = 0.05 
world.apply_settings(settings)

blueprint_library = world.get_blueprint_library()

# 3. Spawn the Ego Vehicle
print("Spawning Ego Vehicle...")
vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
spawn_points = world.get_map().get_spawn_points()
random.shuffle(spawn_points)
ego_vehicle = world.try_spawn_actor(vehicle_bp, spawn_points[0])

if ego_vehicle is None:
    raise RuntimeError("Spawn point occupied! Try running again.")

ego_vehicle.set_autopilot(True) 

for _ in range(10):
    world.tick()

# 4. Setup Cameras
camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))

rgb_bp = blueprint_library.find('sensor.camera.rgb')
rgb_bp.set_attribute('image_size_x', str(width))
rgb_bp.set_attribute('image_size_y', str(height))
rgb_camera = world.spawn_actor(rgb_bp, camera_transform, attach_to=ego_vehicle)

sem_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
sem_bp.set_attribute('image_size_x', str(width))
sem_bp.set_attribute('image_size_y', str(height))
sem_camera = world.spawn_actor(sem_bp, camera_transform, attach_to=ego_vehicle)

# FIX 2: Use Thread-Safe Queues instead of basic dictionaries
image_queue_rgb = queue.Queue()
image_queue_sem = queue.Queue()

rgb_camera.listen(image_queue_rgb.put)
sem_camera.listen(image_queue_sem.put)

# Flush the first few garbage frames
for _ in range(5):
    world.tick()
    _ = image_queue_rgb.get()
    _ = image_queue_sem.get()

# 6. Main Live Display Loop
print("\nLaunching Live Feed! Click the Pygame window and press ESC to exit safely.")
try:
    while True:
        # Step the simulator forward
        world.tick()
        
        # Check for exit commands
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                raise KeyboardInterrupt

        try:
            # FIX 3: Wait patiently for the actual frame data to arrive from the GPU
            image_rgb = image_queue_rgb.get(timeout=2.0)
            image_sem = image_queue_sem.get(timeout=2.0)

            # Process RGB Frame
            array_rgb = np.frombuffer(image_rgb.raw_data, dtype=np.dtype("uint8"))
            array_rgb = np.reshape(array_rgb, (image_rgb.height, image_rgb.width, 4))
            array_rgb = array_rgb[:, :, :3][:, :, ::-1] 
            surface_rgb = pygame.surfarray.make_surface(array_rgb.swapaxes(0, 1))

            # Process Semantic Frame
            image_sem.convert(carla.ColorConverter.CityScapesPalette)
            array_sem = np.frombuffer(image_sem.raw_data, dtype=np.dtype("uint8"))
            array_sem = np.reshape(array_sem, (image_sem.height, image_sem.width, 4))
            array_sem = array_sem[:, :, :3][:, :, ::-1]
            surface_sem = pygame.surfarray.make_surface(array_sem.swapaxes(0, 1))

            # Draw everything to the screen
            display.blit(surface_rgb, (0, 0))          
            display.blit(surface_sem, (width, 0))     
            pygame.display.flip()

        except queue.Empty:
            # If the GPU stutters, just skip the drawing this fraction of a second
            print("Dropped a frame, waiting for GPU...")

        clock.tick(30)

except KeyboardInterrupt:
    print("\nClosing live feed and cleaning up...")
    settings.synchronous_mode = False
    world.apply_settings(settings)
    
    if rgb_camera is not None: rgb_camera.destroy()
    if sem_camera is not None: sem_camera.destroy()
    if ego_vehicle is not None: ego_vehicle.destroy()
    pygame.quit()
    print("Done. Server reset to normal.")