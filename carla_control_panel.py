import sys
import os
import time
import math
import base64
import requests
import cv2
from io import BytesIO
from PIL import Image
import tkinter as tk
from tkinter import messagebox

# Add CARLA PythonAPI to path to import agents
sys.path.append(r"D:\CARLA_0.9.16\PythonAPI\carla")

try:
    import carla
    from agents.navigation.basic_agent import BasicAgent
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from agents.navigation.local_planner import RoadOption
    import numpy as np
except ImportError as e:
    print(f"Error importing CARLA dependencies: {e}")
    print("Please make sure D:\\CARLA_0.9.16 is valid and shapely is installed.")

def get_speed(vehicle):
    """
    Compute speed of a vehicle in Km/h.
        :param vehicle: the vehicle for which speed is calculated
        :return: speed as a float in Km/h
    """
    vel = vehicle.get_velocity()
    return 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

class ShortestRoutePlanner(GlobalRoutePlanner):
    def __init__(self, wmap, sampling_resolution):
        super().__init__(wmap, sampling_resolution)
        # Convert edge weights to physical distance in meters
        for u, v, data in self._graph.edges(data=True):
            entry_wp = data.get('entry_waypoint')
            exit_wp = data.get('exit_waypoint')
            path = data.get('path', [])
            
            # Regular edge
            if data.get('type') not in [RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT]:
                dist = 0.0
                if entry_wp:
                    curr_loc = entry_wp.transform.location
                    for wp in path:
                        dist += curr_loc.distance(wp.transform.location)
                        curr_loc = wp.transform.location
                    if exit_wp:
                        dist += curr_loc.distance(exit_wp.transform.location)
                else:
                    dist = float(len(path) + 1) * self._sampling_resolution
                data['length'] = dist
            else:
                # Lane change edge
                if entry_wp and exit_wp:
                    dist = entry_wp.transform.location.distance(exit_wp.transform.location)
                    data['length'] = dist + 5.0  # Add a 5m penalty to discourage excessive weaving
                else:
                    data['length'] = 5.0

    def _distance_heuristic(self, n1, n2):
        l1 = np.array(self._graph.nodes[n1]['vertex'])
        l2 = np.array(self._graph.nodes[n2]['vertex'])
        return np.linalg.norm(l1 - l2)

class CarlaControlPanel:
    def __init__(self, root):
        self.root = root
        self.root.title("CARLA Autopilot Control Panel")
        self.root.geometry("500x820")
        self.root.resizable(False, False)
        
        # CARLA variables
        self.client = None
        self.world = None
        self.vehicle = None
        self.agent = None
        self.autopilot_running = False
        self.custom_autopilot_running = False
        
        # Custom Autopilot variables
        self.camera = None
        self.collision_sensor = None
        self.latest_frame = None
        self.route_trace = []
        self.frame_number = 0
        self.steer_integral = 0.0
        self.last_steer_error = 0.0
        self.has_crashed = False
        self.backend_available = True
        self.backend_fail_count = 0
        self.avoidance_state = "none"
        self.avoidance_frames = 0
        
        # View options variables
        self.camera_view_var = tk.StringVar(value="Free Cam")
        self.show_path_var = tk.BooleanVar(value=True)
        
        # Style variables (Professional Dark Theme matching specifications)
        self.bg_color = "#0B0F14"
        self.card_color = "#111827"
        self.border_color = "#1F2937"
        self.accent_color = "#3B82F6"
        self.text_color = "#E5E7EB"
        self.text_sec_color = "#9CA3AF"
        
        self.root.configure(bg=self.bg_color)
        
        # Title Label
        title_label = tk.Label(
            self.root, 
            text="CARLA Autopilot Controller", 
            font=("Space Grotesk", 16, "bold"), 
            bg=self.bg_color, 
            fg=self.text_color
        )
        title_label.pack(pady=15)
        
        # 1. Connection Panel
        self.create_connection_card()
        
        # 2. Spectator Panel
        self.create_spectator_card()
        
        # 3. Spawner Panel
        self.create_spawner_card()
        
        # 4. Autopilot Panel
        self.create_autopilot_card()
        
        # 5. Options Panel (Camera view, Path navigation display)
        self.create_options_card()
        
        # 6. Status Log Console
        self.create_status_card()
        
        # Graceful close
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        # Start background update loop
        self.update_tick()

    def create_connection_card(self):
        card = tk.LabelFrame(
            self.root, text=" 1. CARLA Connection ", 
            font=("Space Grotesk", 10, "bold"), 
            bg=self.card_color, fg=self.accent_color, 
            bd=1, relief="solid"
        )
        card.pack(fill="x", padx=20, pady=5)
        
        tk.Label(card, text="Host:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.host_entry = tk.Entry(card, width=12, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid", highlightcolor=self.accent_color)
        self.host_entry.insert(0, "127.0.0.1")
        self.host_entry.grid(row=0, column=1, padx=5, pady=5)
        
        tk.Label(card, text="Port:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=2, padx=5, pady=5, sticky="e")
        self.port_entry = tk.Entry(card, width=6, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.port_entry.insert(0, "2000")
        self.port_entry.grid(row=0, column=3, padx=5, pady=5)
        
        self.connect_btn = tk.Button(
            card, text="Connect", 
            command=self.connect_carla, 
            font=("Inter", 9, "bold"),
            bg=self.accent_color, fg="white", 
            activebackground="#2563eb", activeforeground="white",
            relief="flat", width=10
        )
        self.connect_btn.grid(row=0, column=4, padx=10, pady=5)
        
        self.status_label = tk.Label(card, text="Status: Disconnected", bg=self.card_color, fg="#EF4444", font=("Inter", 9, "bold"))
        self.status_label.grid(row=1, column=0, columnspan=5, pady=5)

    def create_spectator_card(self):
        card = tk.LabelFrame(
            self.root, text=" 2. Spectator Coordinates ", 
            font=("Space Grotesk", 10, "bold"), 
            bg=self.card_color, fg=self.accent_color, 
            bd=1, relief="solid"
        )
        card.pack(fill="x", padx=20, pady=5)
        
        self.coords_lbl = tk.Label(
            card, text="X: 0.00 | Y: 0.00 | Z: 0.00 | Yaw: 0.00", 
            bg=self.card_color, fg=self.text_color, 
            font=("Courier", 10, "bold")
        )
        self.coords_lbl.pack(pady=10)
        
        self.get_coords_btn = tk.Button(
            card, text="Get Spectator Coordinates", 
            command=self.get_spectator_coords, 
            font=("Inter", 9, "bold"),
            bg=self.accent_color, fg="white", 
            activebackground="#2563eb", activeforeground="white",
            relief="flat", state="disabled"
        )
        self.get_coords_btn.pack(pady=5, ipadx=10)

    def create_spawner_card(self):
        card = tk.LabelFrame(
            self.root, text=" 3. Spawn Tesla Model 3 ", 
            font=("Space Grotesk", 10, "bold"), 
            bg=self.card_color, fg=self.accent_color, 
            bd=1, relief="solid"
        )
        card.pack(fill="x", padx=20, pady=5)
        
        input_frame = tk.Frame(card, bg=self.card_color)
        input_frame.pack(pady=5)
        
        # Row 1: X, Y
        tk.Label(input_frame, text="X:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=0, padx=2)
        self.spawn_x = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.spawn_x.grid(row=0, column=1, padx=5)
        
        tk.Label(input_frame, text="Y:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=2, padx=2)
        self.spawn_y = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.spawn_y.grid(row=0, column=3, padx=5)
        
        # Row 2: Z, Yaw
        tk.Label(input_frame, text="Z:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=1, column=0, padx=2, pady=5)
        self.spawn_z = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.spawn_z.grid(row=1, column=1, padx=5, pady=5)
        
        tk.Label(input_frame, text="Yaw:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=1, column=2, padx=2, pady=5)
        self.spawn_yaw = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.spawn_yaw.grid(row=1, column=3, padx=5, pady=5)
        
        btn_frame = tk.Frame(card, bg=self.card_color)
        btn_frame.pack(pady=5)
        
        self.autofill_btn = tk.Button(
            btn_frame, text="Autofill from Spectator", 
            command=self.autofill_spawn, 
            font=("Inter", 9, "bold"),
            bg="#1F2937", fg=self.text_color, 
            activebackground=self.border_color, activeforeground=self.text_color,
            relief="flat", state="disabled"
        )
        self.autofill_btn.grid(row=0, column=0, padx=5)
        
        self.spawn_btn = tk.Button(
            btn_frame, text="Spawn Tesla", 
            command=self.spawn_tesla, 
            font=("Inter", 9, "bold"),
            bg=self.accent_color, fg="white", 
            activebackground="#2563eb", activeforeground="white",
            relief="flat", state="disabled"
        )
        self.spawn_btn.grid(row=0, column=1, padx=5)
        
        self.remove_btn = tk.Button(
            btn_frame, text="Remove Tesla", 
            command=self.remove_tesla, 
            font=("Inter", 9, "bold"),
            bg="#EF4444", fg="white", 
            activebackground="#DC2626", activeforeground="white",
            relief="flat", state="disabled"
        )
        self.remove_btn.grid(row=0, column=2, padx=5)
        
        self.spawn_status = tk.Label(card, text="Status: No vehicle spawned", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color)
        self.spawn_status.pack(pady=5)

    def create_autopilot_card(self):
        card = tk.LabelFrame(
            self.root, text=" 4. Navigate Autopilot ", 
            font=("Space Grotesk", 10, "bold"), 
            bg=self.card_color, fg=self.accent_color, 
            bd=1, relief="solid"
        )
        card.pack(fill="x", padx=20, pady=5)
        
        input_frame = tk.Frame(card, bg=self.card_color)
        input_frame.pack(pady=5)
        
        tk.Label(input_frame, text="Target X:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=0, padx=2)
        self.target_x = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.target_x.grid(row=0, column=1, padx=5)
        
        tk.Label(input_frame, text="Target Y:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=2, padx=2)
        self.target_y = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.target_y.grid(row=0, column=3, padx=5)
        
        tk.Label(input_frame, text="Target Z:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=4, padx=2)
        self.target_z = tk.Entry(input_frame, width=8, font=("Inter", 9), bg=self.bg_color, fg=self.text_color, bd=1, relief="solid")
        self.target_z.grid(row=0, column=5, padx=5)
        
        btn_frame = tk.Frame(card, bg=self.card_color)
        btn_frame.pack(pady=5)
        
        self.autofill_target_btn = tk.Button(
            btn_frame, text="Set Dest. from Spectator", 
            command=self.autofill_target, 
            font=("Inter", 9, "bold"),
            bg="#1F2937", fg=self.text_color, 
            activebackground=self.border_color, activeforeground=self.text_color,
            relief="flat", state="disabled"
        )
        self.autofill_target_btn.grid(row=0, column=0, padx=5)
        
        self.autopilot_btn = tk.Button(
            btn_frame, text="Start Autopilot", 
            command=self.toggle_autopilot, 
            font=("Inter", 9, "bold"),
            bg=self.accent_color, fg="white", 
            activebackground="#2563eb", activeforeground="white",
            relief="flat", state="disabled"
        )
        self.autopilot_btn.grid(row=0, column=1, padx=5)
        
        self.custom_btn = tk.Button(
            btn_frame, text="Start Custom Autopilot", 
            command=self.toggle_custom_autopilot, 
            font=("Inter", 9, "bold"),
            bg=self.accent_color, fg="white", 
            activebackground="#2563eb", activeforeground="white",
            relief="flat", state="disabled"
        )
        self.custom_btn.grid(row=0, column=2, padx=5)
        
        self.autopilot_status = tk.Label(card, text="Autopilot Status: Idle", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color)
        self.autopilot_status.pack(pady=5)

    def connect_carla(self):
        host = self.host_entry.get()
        try:
            port = int(self.port_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Port must be an integer.")
            return
            
        try:
            self.status_label.config(text="Connecting...", fg="orange")
            self.root.update()
            
            self.client = carla.Client(host, port)
            self.client.set_timeout(20.0)
            self.world = self.client.get_world()
            
            self.status_label.config(text=f"Status: Connected (Town {self.world.get_map().name.split('/')[-1]})", fg="#10B981")
            
            # Enable buttons
            self.get_coords_btn.config(state="normal")
            self.autofill_btn.config(state="normal")
            self.spawn_btn.config(state="normal")
            self.remove_btn.config(state="normal")
            self.autofill_target_btn.config(state="normal")
            self.autopilot_btn.config(state="normal")
            self.custom_btn.config(state="normal")
        except Exception as e:
            self.status_label.config(text="Status: Connection Failed", fg="#EF4444")
            messagebox.showerror("Connection Error", f"Could not connect to CARLA simulator: {e}")

    def get_spectator_coords(self):
        if not self.world:
            return None
        try:
            spectator = self.world.get_spectator()
            transform = spectator.get_transform()
            loc = transform.location
            rot = transform.rotation
            
            coord_str = f"X: {loc.x:.2f} | Y: {loc.y:.2f} | Z: {loc.z:.2f} | Yaw: {rot.yaw:.2f}"
            self.coords_lbl.config(text=coord_str)
            return loc.x, loc.y, loc.z, rot.yaw
        except Exception as e:
            messagebox.showerror("Error", f"Failed to get spectator coordinates: {e}")
            return None

    def autofill_spawn(self):
        coords = self.get_spectator_coords()
        if coords:
            x, y, z, yaw = coords
            self.spawn_x.delete(0, tk.END)
            self.spawn_x.insert(0, f"{x:.2f}")
            self.spawn_y.delete(0, tk.END)
            self.spawn_y.insert(0, f"{y:.2f}")
            self.spawn_z.delete(0, tk.END)
            self.spawn_z.insert(0, f"{z:.2f}")
            self.spawn_yaw.delete(0, tk.END)
            self.spawn_yaw.insert(0, f"{yaw:.2f}")

    def autofill_target(self):
        coords = self.get_spectator_coords()
        if coords:
            x, y, z, _ = coords
            self.target_x.delete(0, tk.END)
            self.target_x.insert(0, f"{x:.2f}")
            self.target_y.delete(0, tk.END)
            self.target_y.insert(0, f"{y:.2f}")
            self.target_z.delete(0, tk.END)
            self.target_z.insert(0, f"{z:.2f}")

    def spawn_tesla(self):
        if not self.world:
            return
            
        try:
            # Clean up old vehicle safely
            if self.vehicle is not None:
                try:
                    self.vehicle.destroy()
                except Exception as ex:
                    print(f"Safe cleanup warning: failed to destroy old vehicle: {ex}")
                self.vehicle = None
            
            # Clean up sensors
            self.cleanup_sensors()
                
            x = float(self.spawn_x.get())
            y = float(self.spawn_y.get())
            z = float(self.spawn_z.get())
            yaw = float(self.spawn_yaw.get())
            
            blueprint_library = self.world.get_blueprint_library()
            tesla_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
            
            # Spawn slightly above requested Z coordinate to prevent clipping ground
            spawn_transform = carla.Transform(
                carla.Location(x=x, y=y, z=z + 0.5),
                carla.Rotation(yaw=yaw)
            )
            
            self.vehicle = self.world.spawn_actor(tesla_bp, spawn_transform)
            
            # Set camera view mode to Third-Person on spawn
            self.camera_view_var.set("Third-Person")
            
            # Teleport spectator to follow vehicle (behind and looking down)
            spectator = self.world.get_spectator()
            yaw_rad = math.radians(yaw)
            
            # Calculate spectator offset (12m behind vehicle, 6m above)
            spec_loc = carla.Location(
                x = x - 12.0 * math.cos(yaw_rad),
                y = y - 12.0 * math.sin(yaw_rad),
                z = z + 6.0
            )
            spec_rot = carla.Rotation(pitch=-20.0, yaw=yaw, roll=0.0)
            spectator.set_transform(carla.Transform(spec_loc, spec_rot))
            
            self.spawn_status.config(text=f"Status: Spawned at X:{x:.1f}, Y:{y:.1f}", fg="#10B981")
            
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid decimal coordinates.")
        except Exception as e:
            messagebox.showerror("Spawn Error", f"Failed to spawn vehicle: {e}")

    def remove_tesla(self):
        # Stop autopilot if running
        if self.autopilot_running:
            self.autopilot_running = False
            self.autopilot_btn.config(text="Start Autopilot", bg=self.accent_color)
            self.autopilot_status.config(text="Autopilot Status: Stopped", fg=self.text_sec_color)
            
        if self.custom_autopilot_running:
            self.stop_custom_autopilot()
            
        # Destroy vehicle tracked by controller
        if self.vehicle:
            try:
                self.vehicle.destroy()
            except Exception:
                pass
            self.vehicle = None
            
        # Clean up any other orphaned Teslas in the world
        if self.world:
            try:
                actor_list = self.world.get_actors()
                tesla_actors = actor_list.filter("vehicle.tesla.model3")
                for actor in tesla_actors:
                    try:
                        actor.destroy()
                    except Exception:
                        pass
            except Exception as e:
                print(f"Error cleaning up vehicles: {e}")
                
        self.spawn_status.config(text="Status: No vehicle spawned", fg=self.text_sec_color)
        self.camera_view_var.set("Free Cam")

    def toggle_autopilot(self):
        if not self.vehicle:
            messagebox.showerror("Error", "Please spawn a Tesla first.")
            return
            
        if self.autopilot_running:
            # Stop
            self.autopilot_running = False
            self.autopilot_btn.config(text="Start Autopilot", bg=self.accent_color)
            self.autopilot_status.config(text="Autopilot Status: Stopped", fg=self.text_sec_color)
            self.vehicle.apply_control(carla.VehicleControl(hand_brake=True))
        else:
            # Start
            try:
                tx = float(self.target_x.get())
                ty = float(self.target_y.get())
                tz = float(self.target_z.get())
                
                target_loc = carla.Location(x=tx, y=ty, z=tz)
                
                # Instantiate ShortestRoutePlanner to ensure shortest route (exact physical distance metrics)
                grp = ShortestRoutePlanner(self.world.get_map(), 2.0)
                # Instantiate BasicAgent with the custom shortest-path router
                self.agent = BasicAgent(self.vehicle, target_speed=30.0, grp_inst=grp)
                self.agent.set_destination(target_loc)
                
                self.autopilot_running = True
                self.autopilot_btn.config(text="Stop Autopilot", bg="#EF4444")
                self.autopilot_status.config(text=f"Autopilot Status: Driving to {tx:.1f}, {ty:.1f}", fg="#10B981")
                
                # Start tick loop
                self.autopilot_tick()
            except ValueError:
                messagebox.showerror("Input Error", "Please enter valid decimal destination coordinates.")
            except Exception as e:
                messagebox.showerror("Navigation Error", f"Failed to initialize autopilot: {e}")

    def autopilot_tick(self):
        if not self.autopilot_running or not self.vehicle or not self.agent:
            return
            
        try:
            if self.agent.done():
                self.autopilot_running = False
                self.autopilot_btn.config(text="Start Autopilot", bg=self.accent_color)
                self.autopilot_status.config(text="Autopilot Status: Destination Reached!", fg="#10B981")
                self.vehicle.apply_control(carla.VehicleControl(hand_brake=True))
                return
                
            control = self.agent.run_step()
            self.vehicle.apply_control(control)
            
            # Tick again in 50ms (20Hz loop)
            self.root.after(50, self.autopilot_tick)
        except Exception as e:
            print(f"Error in autopilot loop: {e}")
            self.autopilot_running = False
            self.autopilot_btn.config(text="Start Autopilot", bg=self.accent_color)
            self.autopilot_status.config(text="Autopilot Error: Stopped", fg="#EF4444")

    def create_options_card(self):
        card = tk.LabelFrame(
            self.root, text=" 5. Camera & Navigation Options ", 
            font=("Space Grotesk", 10, "bold"), 
            bg=self.card_color, fg=self.accent_color, 
            bd=1, relief="solid"
        )
        card.pack(fill="x", padx=20, pady=5)
        
        options_frame = tk.Frame(card, bg=self.card_color)
        options_frame.pack(pady=5)
        
        # Camera view option
        tk.Label(options_frame, text="View Mode:", font=("Inter", 9), bg=self.card_color, fg=self.text_sec_color).grid(row=0, column=0, padx=5, sticky="w")
        
        self.view_free_rb = tk.Radiobutton(
            options_frame, text="Free Cam", variable=self.camera_view_var, value="Free Cam",
            font=("Inter", 9), bg=self.card_color, fg=self.text_color,
            selectcolor=self.bg_color, activebackground=self.card_color, activeforeground=self.text_color,
            bd=0, highlightthickness=0
        )
        self.view_free_rb.grid(row=0, column=1, padx=5)
        
        self.view_third_rb = tk.Radiobutton(
            options_frame, text="Third-Person", variable=self.camera_view_var, value="Third-Person",
            font=("Inter", 9), bg=self.card_color, fg=self.text_color,
            selectcolor=self.bg_color, activebackground=self.card_color, activeforeground=self.text_color,
            bd=0, highlightthickness=0
        )
        self.view_third_rb.grid(row=0, column=2, padx=5)
        
        self.view_car_rb = tk.Radiobutton(
            options_frame, text="Car View", variable=self.camera_view_var, value="Car View",
            font=("Inter", 9), bg=self.card_color, fg=self.text_color,
            selectcolor=self.bg_color, activebackground=self.card_color, activeforeground=self.text_color,
            bd=0, highlightthickness=0
        )
        self.view_car_rb.grid(row=0, column=3, padx=5)
        
        # Show path option
        self.show_path_cb = tk.Checkbutton(
            card, text="Show Navigation Path (<<)", variable=self.show_path_var,
            font=("Inter", 9, "bold"), bg=self.card_color, fg=self.text_color,
            selectcolor=self.bg_color, activebackground=self.card_color, activeforeground=self.text_color,
            bd=0, highlightthickness=0
        )
        self.show_path_cb.pack(pady=5)

    def get_spectator_coords_silent(self):
        if not self.world:
            return
        try:
            spectator = self.world.get_spectator()
            transform = spectator.get_transform()
            loc = transform.location
            rot = transform.rotation
            coord_str = f"X: {loc.x:.2f} | Y: {loc.y:.2f} | Z: {loc.z:.2f} | Yaw: {rot.yaw:.2f}"
            self.coords_lbl.config(text=coord_str)
        except Exception:
            pass

    def update_tick(self):
        if not self.world:
            # Re-schedule and return if not connected
            self.root.after(100, self.update_tick)
            return

        try:
            # 1. Dynamically update spectator coordinates in the GUI
            self.get_spectator_coords_silent()

            # 2. Camera tracking logic
            if self.vehicle:
                view_mode = self.camera_view_var.get()
                if view_mode == "Car View":
                    # First-Person interior view
                    vehicle_transform = self.vehicle.get_transform()
                    forward_vec = vehicle_transform.get_forward_vector()
                    right_vec = vehicle_transform.get_right_vector()
                    up_vec = vehicle_transform.get_up_vector()
                    
                    cockpit_loc = vehicle_transform.location + \
                                  forward_vec * 0.45 - \
                                  right_vec * 0.3 + \
                                  up_vec * 1.1
                    
                    spectator = self.world.get_spectator()
                    spectator.set_transform(carla.Transform(
                        cockpit_loc,
                        carla.Rotation(pitch=-5.0, yaw=vehicle_transform.rotation.yaw, roll=0.0)
                    ))
                elif view_mode == "Third-Person":
                    # Third-Person follow view
                    vehicle_transform = self.vehicle.get_transform()
                    loc = vehicle_transform.location
                    yaw = vehicle_transform.rotation.yaw
                    yaw_rad = math.radians(yaw)
                    
                    spec_loc = carla.Location(
                        x = loc.x - 12.0 * math.cos(yaw_rad),
                        y = loc.y - 12.0 * math.sin(yaw_rad),
                        z = loc.z + 6.0
                    )
                    spec_rot = carla.Rotation(pitch=-20.0, yaw=yaw, roll=0.0)
                    spectator = self.world.get_spectator()
                    spectator.set_transform(carla.Transform(spec_loc, spec_rot))

            # 3. Path navigation display logic
            if self.show_path_var.get():
                debug = self.world.debug
                if self.autopilot_running and self.agent:
                    plan = self.agent.get_local_planner().get_plan()
                    for waypoint, _ in list(plan)[:35]:
                        loc = waypoint.transform.location + carla.Location(z=0.3)
                        debug.draw_string(
                            loc, "<<", draw_shadow=False, 
                            color=carla.Color(r=59, g=130, b=246), life_time=0.1
                        )
                elif self.custom_autopilot_running and self.route_trace and self.vehicle:
                    ego_loc = self.vehicle.get_location()
                    closest_idx = 0
                    min_dist = float('inf')
                    for idx, (wp, _) in enumerate(self.route_trace):
                        dist = ego_loc.distance(wp.transform.location)
                        if dist < min_dist:
                            min_dist = dist
                            closest_idx = idx
                    
                    upcoming = self.route_trace[closest_idx : closest_idx + 35]
                    for wp, _ in upcoming:
                        loc = wp.transform.location + carla.Location(z=0.3)
                        debug.draw_string(
                            loc, "<<", draw_shadow=False, 
                            color=carla.Color(r=59, g=130, b=246), life_time=0.1
                        )
        except Exception as e:
            print(f"Error in update tick loop: {e}")

        # Schedule next iteration (20Hz)
        self.root.after(50, self.update_tick)

    def create_status_card(self):
        card = tk.LabelFrame(
            self.root, text=" 6. System Status Log ", 
            font=("Space Grotesk", 10, "bold"), 
            bg=self.card_color, fg=self.accent_color, 
            bd=1, relief="solid"
        )
        card.pack(fill="both", expand=True, padx=20, pady=10)
        
        self.status_console = tk.Text(
            card, height=6, font=("Courier", 9), 
            bg=self.bg_color, fg=self.text_color, 
            state="disabled", wrap="word", 
            bd=1, relief="solid", highlightthickness=0
        )
        self.status_console.pack(fill="both", expand=True, padx=5, pady=5)

    def log_status(self, message):
        self.status_console.config(state="normal")
        timestamp = time.strftime("%H:%M:%S")
        self.status_console.insert(tk.END, f"[{timestamp}] {message}\n")
        self.status_console.see(tk.END)
        self.status_console.config(state="disabled")

    def cleanup_sensors(self):
        if hasattr(self, 'camera') and self.camera:
            try:
                self.camera.listen(lambda image: None)
                self.camera.destroy()
            except Exception:
                pass
            self.camera = None
            
        if hasattr(self, 'collision_sensor') and self.collision_sensor:
            try:
                self.collision_sensor.listen(lambda event: None)
                self.collision_sensor.destroy()
            except Exception:
                pass
            self.collision_sensor = None
        self.latest_frame = None

    def toggle_custom_autopilot(self):
        if not self.vehicle:
            messagebox.showerror("Error", "Please spawn a Tesla first.")
            return
            
        if self.autopilot_running:
            self.toggle_autopilot()
            
        if self.custom_autopilot_running:
            self.stop_custom_autopilot()
        else:
            self.start_custom_autopilot()

    def start_custom_autopilot(self):
        try:
            tx = float(self.target_x.get())
            ty = float(self.target_y.get())
            tz = float(self.target_z.get())
            target_loc = carla.Location(x=tx, y=ty, z=tz)
            
            self.log_status("Initializing Custom Autopilot...")
            self.root.update()
            print("[CUSTOM] Step 1: Parsing destination coordinates done.")
            
            # Setup path routing guidance using ShortestRoutePlanner
            print("[CUSTOM] Step 2: Building ShortestRoutePlanner (this may take a few seconds)...")
            wmap = self.world.get_map()
            print(f"[CUSTOM]   Map loaded: {wmap.name}")
            grp = ShortestRoutePlanner(wmap, 2.0)
            print("[CUSTOM]   Route planner graph built.")
            
            start_wp = wmap.get_waypoint(self.vehicle.get_location())
            end_wp = wmap.get_waypoint(target_loc)
            print(f"[CUSTOM] Step 3: Tracing route from {start_wp.transform.location} to {end_wp.transform.location}...")
            self.route_trace = grp.trace_route(start_wp.transform.location, end_wp.transform.location)
            self.log_status(f"Route planned: {len(self.route_trace)} waypoints.")
            self.root.update()
            print(f"[CUSTOM]   Route has {len(self.route_trace)} waypoints.")
            
            if len(self.route_trace) == 0:
                self.log_status("ERROR: Route planner returned 0 waypoints!")
                messagebox.showerror("Route Error", "Could not find a route between start and destination.")
                return
            
            # Setup camera sensor
            print("[CUSTOM] Step 4: Spawning camera sensor...")
            blueprint_library = self.world.get_blueprint_library()
            camera_bp = blueprint_library.find('sensor.camera.rgb')
            camera_bp.set_attribute('image_size_x', '256')
            camera_bp.set_attribute('image_size_y', '256')
            camera_bp.set_attribute('fov', '100')
            
            camera_transform = carla.Transform(
                carla.Location(x=2.0, y=0.0, z=1.0), 
                carla.Rotation(pitch=-15.0, yaw=0.0, roll=0.0)
            )
            self.camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
            print("[CUSTOM]   Camera spawned.")
            
            self.latest_frame = None
            def on_camera_frame(image):
                array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
                array = np.reshape(array, (image.height, image.width, 4))
                rgb_array = array[:, :, :3]
                self.latest_frame = cv2.cvtColor(rgb_array, cv2.COLOR_BGR2RGB)
                
            self.camera.listen(on_camera_frame)
            
            # Setup collision sensor
            print("[CUSTOM] Step 5: Spawning collision sensor...")
            collision_bp = blueprint_library.find('sensor.other.collision')
            self.collision_sensor = self.world.spawn_actor(collision_bp, carla.Transform(), attach_to=self.vehicle)
            
            self.has_crashed = False
            def on_collision(event):
                self.has_crashed = True
                other_actor = event.other_actor
                self.log_status(f"CRASH DETECTED with {other_actor.type_id}!")
                self.stop_custom_autopilot()
                
            self.collision_sensor.listen(on_collision)
            print("[CUSTOM]   Collision sensor spawned.")
            
            self.frame_number = 0
            self.steer_integral = 0.0
            self.last_steer_error = 0.0
            
            self.custom_autopilot_running = True
            self.custom_btn.config(text="Stop Custom Autopilot", bg="#EF4444")
            self.autopilot_status.config(text=f"Custom Autopilot: Driving to {tx:.1f}, {ty:.1f}", fg="#10B981")
            
            self.log_status("Custom Autopilot Started. Driving!")
            self.root.update()
            print("[CUSTOM] Step 6: All systems go! Starting tick loop.")
            self.custom_autopilot_tick()
            
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid decimal destination coordinates.")
        except Exception as e:
            print(f"[CUSTOM] STARTUP EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            self.log_status(f"Startup failed: {e}")
            messagebox.showerror("Custom Autopilot Error", f"Failed to initialize custom autopilot: {e}")
            self.cleanup_sensors()

    def stop_custom_autopilot(self):
        self.custom_autopilot_running = False
        self.custom_btn.config(text="Start Custom Autopilot", bg=self.accent_color)
        self.autopilot_status.config(text="Autopilot Status: Stopped", fg=self.text_sec_color)
        self.log_status("Custom Autopilot Stopped.")
        if self.vehicle:
            try:
                self.vehicle.apply_control(carla.VehicleControl(hand_brake=True, throttle=0.0, brake=1.0))
            except Exception:
                pass
        self.cleanup_sensors()

    def custom_autopilot_tick(self):
        if not self.custom_autopilot_running or not self.vehicle:
            return
            
        try:
            self.frame_number += 1
            
            # Use short timeout for per-tick CARLA API calls (prevents 20s hangs)
            if self.client:
                self.client.set_timeout(2.0)
            
            # Get vehicle transform ONCE at the top (used by obstacle check + waypoint guidance)
            ego_transform = self.vehicle.get_transform()
            ego_loc = ego_transform.location
            ego_yaw_rad = math.radians(ego_transform.rotation.yaw)
            cos_yaw = math.cos(ego_yaw_rad)
            sin_yaw = math.sin(ego_yaw_rad)
            
            # Check destination
            tx = float(self.target_x.get())
            ty = float(self.target_y.get())
            tz = float(self.target_z.get())
            target_loc = carla.Location(x=tx, y=ty, z=tz)
            
            dist_to_dest = ego_loc.distance(target_loc)
            if dist_to_dest < 4.0:
                self.custom_autopilot_running = False
                self.custom_btn.config(text="Start Custom Autopilot", bg=self.accent_color)
                self.autopilot_status.config(text="Custom Autopilot: Destination Reached!", fg="#10B981")
                self.log_status("Destination reached!")
                self.vehicle.apply_control(carla.VehicleControl(hand_brake=True, throttle=0.0, brake=1.0))
                self.cleanup_sensors()
                return
                
            # Check if camera frame is available
            has_vision = False
            preds = np.zeros((256, 256), dtype=np.uint8)
            inference_ms = 0
            
            # Only attempt backend call if backend is known to be available
            # (retry every 50 frames if it was marked down)
            should_try_backend = self.backend_available or (self.frame_number % 50 == 0)
            
            if self.latest_frame is not None and should_try_backend:
                frame_np = np.copy(self.latest_frame)
                
                # 1. Send frame to FastAPI backend for segmentation mask
                try:
                    pil_img = Image.fromarray(frame_np)
                    img_byte_arr = BytesIO()
                    pil_img.save(img_byte_arr, format='JPEG')
                    img_byte_arr = img_byte_arr.getvalue()
                    
                    files = {'file': ('frame.jpg', img_byte_arr, 'image/jpeg')}
                    
                    # Request segmentation prediction from local backend (short timeout!)
                    response = requests.post("http://127.0.0.1:8000/predict-image?classes=1,2,3,4", files=files, timeout=0.3)
                    
                    if response.status_code == 200:
                        resp_data = response.json()
                        inference_ms = resp_data.get("inference_time_ms", 100)
                        
                        mask_b64 = resp_data.get("mask_image", "")
                        mask_bytes = base64.b64decode(mask_b64.split(",")[1])
                        mask_pil = Image.open(BytesIO(mask_bytes)).convert("RGB")
                        mask_np = np.array(mask_pil)
                        
                        preds = np.zeros((256, 256), dtype=np.uint8)
                        preds[np.all(mask_np == [157, 234, 50], axis=-1)] = 1  # Lane markings
                        preds[np.all(mask_np == [107, 142, 35], axis=-1)] = 2  # Vegetation
                        preds[np.all(mask_np == [0, 0, 142], axis=-1)] = 3      # Vehicles
                        preds[np.all(mask_np == [244, 35, 232], axis=-1)] = 4    # Sidewalks
                        has_vision = True
                        self.backend_available = True
                        self.backend_fail_count = 0
                except Exception:
                    self.backend_fail_count += 1
                    if self.backend_fail_count >= 3:
                        self.backend_available = False
                        if self.backend_fail_count == 3:
                            print("[CUSTOM] Backend unavailable, switching to waypoint-only mode (retries every 50 frames)")
                
            # 2. Safety constraint: Footpath / Sidewalk check directly in front of the vehicle
            sidewalk_override = False
            steer_override = 0.0
            
            if has_vision:
                front_sidewalk_mask = (preds[200:255, 96:160] == 4)
                if np.any(front_sidewalk_mask):
                    sidewalk_override = True
                    left_side_sw = np.sum(preds[200:255, 96:128] == 4)
                    right_side_sw = np.sum(preds[200:255, 128:160] == 4)
                    if left_side_sw > right_side_sw:
                        steer_override = 0.75  # steer right
                    else:
                        steer_override = -0.75 # steer left
                    
            # 3. Safety constraint: Obstacle detection & Avoidance
            # Use collision sensor (already attached) for crash detection.
            avoidance_steer = 0.0
            avoidance_throttle = 0.0
            
            if self.avoidance_frames > 0:
                self.avoidance_frames -= 1
                if self.avoidance_state == "reversing":
                    avoidance_throttle = -0.8  # Stronger throttle to overcome inertia
                    avoidance_steer = 0.0
                elif self.avoidance_state == "turning_left":
                    avoidance_throttle = 0.5
                    avoidance_steer = -0.8
                elif self.avoidance_state == "turning_right":
                    avoidance_throttle = 0.5
                    avoidance_steer = 0.8
            else:
                self.avoidance_state = "none"
                if has_vision:
                    # Check for vehicles (3) and vegetation (2) directly in front of the vehicle
                    # y: 200-256 (bottom = close), x: 96-160 (center section)
                    close_obstacles = np.sum((preds[200:256, 96:160] == 3) | (preds[200:256, 96:160] == 2))
                    
                    if close_obstacles > 300: # Threshold for 'blocked'
                        # We are blocked. Decide how to avoid.
                        left_space = np.sum((preds[180:256, 32:96] == 2) | (preds[180:256, 32:96] == 3) | (preds[180:256, 32:96] == 4))
                        right_space = np.sum((preds[180:256, 160:224] == 2) | (preds[180:256, 160:224] == 3) | (preds[180:256, 160:224] == 4))
                        
                        print(f"[AVOIDANCE] Blocked! Front: {close_obstacles}px, Left: {left_space}px, Right: {right_space}px")
                        
                        if left_space > 500 and right_space > 500:
                            # Both sides blocked, reverse
                            self.avoidance_state = "reversing"
                            self.avoidance_frames = 30  # Give it 3 seconds to actually move
                        elif left_space < right_space:
                            # Left is clearer
                            self.avoidance_state = "turning_left"
                            self.avoidance_frames = 20
                        else:
                            # Right is clearer
                            self.avoidance_state = "turning_right"
                            self.avoidance_frames = 20
                            
                        # Start avoidance maneuver immediately
                        self.avoidance_frames -= 1
                        if self.avoidance_state == "reversing":
                            avoidance_throttle = -0.8
                            avoidance_steer = 0.0
                        elif self.avoidance_state == "turning_left":
                            avoidance_throttle = 0.5
                            avoidance_steer = -0.8
                        elif self.avoidance_state == "turning_right":
                            avoidance_throttle = 0.5
                            avoidance_steer = 0.8
                
            # 4. Lane Tracking Control (hybrid centroid + route guidance)
            steering_error = 0.0
            if has_vision:
                errors = []
                for y in range(160, 210):
                    lane_pixels = np.where(preds[y, :] == 1)[0]
                    left_marking = [x for x in lane_pixels if x < 128]
                    right_marking = [x for x in lane_pixels if x >= 128]
                    
                    sidewalk_pixels = np.where(preds[y, :] == 4)[0]
                    left_sidewalk = [x for x in sidewalk_pixels if x < 128]
                    right_sidewalk = [x for x in sidewalk_pixels if x >= 128]
                    
                    left_boundary = max(left_marking) if left_marking else (max(left_sidewalk) if left_sidewalk else None)
                    right_boundary = min(right_marking) if right_marking else (min(right_sidewalk) if right_sidewalk else None)
                    
                    if left_boundary is not None and right_boundary is not None:
                        lane_center = (left_boundary + right_boundary) / 2.0
                        errors.append(lane_center - 128.0)
                    elif left_boundary is not None:
                        errors.append((left_boundary + 60.0) - 128.0)
                    elif right_boundary is not None:
                        errors.append((right_boundary - 60.0) - 128.0)
                        
                if errors:
                    steering_error = np.mean(errors) / 128.0
                
            # 5. Waypoint guidance — compute local-frame steering using manual trig
            wp_steering_error = 0.0
            target_wp = None
            
            # Prune passed waypoints from route_trace to keep guidance accurate
            while len(self.route_trace) > 1:
                first_wp_loc = self.route_trace[0][0].transform.location
                if ego_loc.distance(first_wp_loc) < 3.0:
                    self.route_trace.pop(0)
                else:
                    break
            
            # Find a waypoint 5-15m ahead for steering guidance
            for wp, opt in self.route_trace:
                dist = ego_loc.distance(wp.transform.location)
                if 5.0 <= dist <= 15.0:
                    target_wp = wp
                    break
            
            # If no waypoint in range, pick the closest future one
            if target_wp is None and len(self.route_trace) > 0:
                target_wp = self.route_trace[min(2, len(self.route_trace) - 1)][0]
            
            # If route is exhausted, steer directly toward destination
            if target_wp is None:
                dx = float(self.target_x.get()) - ego_loc.x
                dy = float(self.target_y.get()) - ego_loc.y
                local_x = dx * cos_yaw + dy * sin_yaw
                local_y = -dx * sin_yaw + dy * cos_yaw
                wp_steering_error = local_y / max(2.0, abs(local_x))
                wp_steering_error = max(-1.0, min(1.0, wp_steering_error))
            else:
                wp_loc = target_wp.transform.location
                # Transform world-space waypoint to vehicle-local coordinates via trig
                dx = wp_loc.x - ego_loc.x
                dy = wp_loc.y - ego_loc.y
                # Rotate into vehicle local frame (forward = +x_local, left = +y_local)
                local_x = dx * cos_yaw + dy * sin_yaw
                local_y = -dx * sin_yaw + dy * cos_yaw
                # Steering error = how far left/right the waypoint is, normalized by forward distance
                wp_steering_error = local_y / max(2.0, abs(local_x))
                wp_steering_error = max(-1.0, min(1.0, wp_steering_error))
                
            # Blend global path guidance and local lane keeping
            if has_vision and steering_error != 0.0:
                # We have both vision and waypoint data — blend them
                if target_wp and (target_wp.is_junction or ego_loc.distance(target_wp.transform.location) < 3.0):
                    final_steering_error = 0.8 * wp_steering_error + 0.2 * steering_error
                else:
                    final_steering_error = 0.6 * steering_error + 0.4 * wp_steering_error
            else:
                # No vision data — rely 100% on waypoint guidance
                final_steering_error = wp_steering_error
                
            # 6. PID Calculation
            dt = 0.1
            self.steer_integral += final_steering_error * dt
            self.steer_integral = max(-0.5, min(0.5, self.steer_integral))
            derivative = (final_steering_error - self.last_steer_error) / dt
            self.last_steer_error = final_steering_error
            
            Kp = 1.3
            Ki = 0.02
            Kd = 0.18
            steer = Kp * final_steering_error + Ki * self.steer_integral + Kd * derivative
            steer = max(-1.0, min(1.0, steer))
            
            # Apply safety overrides and speed control
            current_speed = get_speed(self.vehicle)
            target_speed = 15.0  # km/h — comfortable cruising speed
            is_reversing = False
            
            # Speed control
            speed_error = target_speed - current_speed
            if speed_error > 0:
                throttle = min(0.5, 0.15 + 0.05 * speed_error)
                brake = 0.0
            else:
                throttle = 0.0
                brake = min(0.4, 0.08 * abs(speed_error))
                
            status_text = "Waypoint-Only" if not has_vision else "Following Lane"
            
            if self.avoidance_state != "none":
                steer = avoidance_steer
                if avoidance_throttle < 0:
                    throttle = -avoidance_throttle
                    brake = 0.0
                    is_reversing = True
                else:
                    throttle = avoidance_throttle
                    brake = 0.0
                    is_reversing = False
                status_text = f"Avoidance: {self.avoidance_state.replace('_', ' ').title()}"
            elif sidewalk_override:
                steer = steer_override
                throttle = 0.04
                brake = 0.25
                status_text = "Footpath Avoidance Active!"
                
            # Apply to car
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=throttle,
                steer=steer,
                brake=brake,
                hand_brake=False,
                reverse=is_reversing
            ))
            
            # Log status (every 5 frames to reduce spam)
            if self.frame_number % 5 == 0:
                msg = (f"F#{self.frame_number} | Spd:{current_speed:.1f} | Str:{steer:.2f} | "
                       f"Dst:{dist_to_dest:.0f}m | {status_text}")
                self.log_status(msg)
                print(f"[TICK] {msg}")
            
        except Exception as e:
            self.log_status(f"Error in custom loop: {e}")
            print(f"[TICK ERROR] {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Restore longer timeout for non-tick operations
            if self.client:
                try:
                    self.client.set_timeout(20.0)
                except Exception:
                    pass
            
        # Schedule next iteration
        self.root.after(100, self.custom_autopilot_tick)

    def on_close(self):
        self.autopilot_running = False
        self.custom_autopilot_running = False
        self.cleanup_sensors()
        if self.vehicle:
            try:
                self.vehicle.destroy()
            except Exception:
                pass
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = CarlaControlPanel(root)
    root.mainloop()
