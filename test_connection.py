import carla

def main():
    print("Attempting to connect to CARLA server on localhost:2000...")
    try:
        # Connect to the client
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0) # seconds
        
        # Retrieve server version
        server_version = client.get_server_version()
        client_version = client.get_client_version()
        
        print("\nConnection Successful!")
        print(f"Server Version: {server_version}")
        print(f"Client Version: {client_version}")
        
        # Fetch available maps as a basic API test
        maps = client.get_available_maps()
        print(f"\nAvailable Maps in Simulator ({len(maps)}):")
        for m in sorted(maps):
            print(f"  - {m}")
            
    except Exception as e:
        print(f"\nFailed to connect to CARLA server: {e}")
        print("Please ensure that CarlaUE4.exe is running and firewall permissions are allowed.")

if __name__ == "__main__":
    main()
