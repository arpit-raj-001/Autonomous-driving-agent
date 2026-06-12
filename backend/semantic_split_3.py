import carla
import os
import queue
import random
import re

# --- CONFIGURATION ---
save_folder = r"D:\CARLA_0.9.16\training_images"
photos_per_town = 100  
res_x, res_y = '512', '512'  

# Expanded to 10 towns
towns_to_visit = [
    'Town01_Opt', 'Town02_Opt', 'Town03_Opt', 'Town04_Opt', 'Town05_Opt',
    'Town06_Opt', 'Town07_Opt', 'Town10_Opt', 'Town11_Opt', 'Town12_Opt'
]

os.makedirs(save_folder, exist_ok=True)

def get_next_filename_index(town_name):
    """Checks the folder for the highest existing index for a specific town."""
    existing_files = os.listdir(save_folder)
    indices = []
    # Looks for files like 'normal_Town01_Opt_0045.png'
    pattern = re.compile(rf"normal_{town_name}_(\d+)\.png")
    for f in existing_files:
        match = pattern.match(f)
        if match:
            indices.append(int(match.group(1)))
    return max(indices) + 1 if indices else 1

print("Connecting to simulator...")
client = carla.Client('localhost', 2000)
client.set_timeout(120.0) 

for current_town in towns_to_visit:
    print(f"\n==================================================")
    print(f"Loading Map: {current_town} ... Please wait.")
    print(f"==================================================")
    
    world = client.load_world(current_town)
    settings = world.get_settings()
    settings.synchronous_mode = True  
    settings.fixed_delta_seconds = 0.1 
    world.apply_settings(settings)

    blueprint_library = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()

    # 1. Spawn Ego Vehicle
    print("Spawning Ego Vehicle...")
    ego_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
    ego_vehicle = world.try_spawn_actor(ego_bp, spawn_points[0])

    # 2. Spawn 35 Traffic Vehicles
    print("Spawning 35 Traffic Vehicles...")
    traffic_vehicles = []
    car_blueprints = blueprint_library.filter('vehicle.*')
    for _ in range(35):
        bp = random.choice(car_blueprints)
        v = world.try_spawn_actor(bp, random.choice(spawn_points))
        if v is not None:
            traffic_vehicles.append(v)

    # --- CAMERA SETUP ---
    camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))

    def take_snapshot(camera_type, filename, is_semantic=False):
        bp = blueprint_library.find(camera_type)
        bp.set_attribute('image_size_x', res_x)
        bp.set_attribute('image_size_y', res_y)
        camera = world.spawn_actor(bp, camera_transform, attach_to=ego_vehicle)
        
        for _ in range(5): world.tick()
        
        image_queue = queue.Queue()
        camera.listen(image_queue.put)
        
        img = None
        for _ in range(5):
            world.tick()
            try:
                img = image_queue.get(timeout=10.0)
                break
            except queue.Empty:
                continue
        
        if img:
            filepath = os.path.join(save_folder, filename)
            if is_semantic:
                img.save_to_disk(filepath, carla.ColorConverter.CityScapesPalette)
            else:
                img.save_to_disk(filepath)
        
        camera.stop()
        camera.destroy()

    # --- TELEPORTATION DATASET LOOP ---
    start_idx = get_next_filename_index(current_town)
    print(f"Starting Image Capture for {current_town} from index {start_idx}")

    for i in range(start_idx, start_idx + photos_per_town):
        photo_num = f"{i:04d}" 
        
        random.shuffle(spawn_points)
        ego_vehicle.set_transform(spawn_points[0])
        
        for j, vehicle in enumerate(traffic_vehicles):
            vehicle.set_transform(spawn_points[j+1])
            
        for _ in range(10): world.tick()
            
        take_snapshot('sensor.camera.rgb', f'normal_{current_town}_{photo_num}.png')
        take_snapshot('sensor.camera.semantic_segmentation', f'semantic_{current_town}_{photo_num}.png', is_semantic=True)
        
        if (i - start_idx + 1) % 10 == 0:
            print(f"Captured {i - start_idx + 1}/{photos_per_town} images in {current_town}")

    # Cleanup
    ego_vehicle.destroy()
    for v in traffic_vehicles: v.destroy()

settings.synchronous_mode = False
world.apply_settings(settings)
print(f"\nSuccess! Total image pairs: {len(os.listdir(save_folder)) // 2}")