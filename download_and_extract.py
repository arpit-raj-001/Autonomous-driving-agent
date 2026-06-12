import os
import sys
import urllib.request
import zipfile

def download_file(url, dest_path):
    print(f"Downloading CARLA from {url}...")
    print(f"Saving to {dest_path}...")
    
    # Custom opener to set a standard User-Agent for SourceForge
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
    urllib.request.install_opener(opener)
    
    try:
        response = urllib.request.urlopen(url)
        total_size = int(response.info().get('Content-Length', 0))
        
        block_size = 1024 * 1024  # 1 MB
        downloaded = 0
        
        with open(dest_path, 'wb') as f:
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                downloaded += len(buffer)
                f.write(buffer)
                
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    megabytes = downloaded / (1024 * 1024)
                    total_megabytes = total_size / (1024 * 1024)
                    sys.stdout.write(f"\rProgress: {percent:.2f}% ({megabytes:.1f}/{total_megabytes:.1f} MB)")
                    sys.stdout.flush()
        print("\nDownload completed successfully!")
    except Exception as e:
        print(f"\nError downloading file: {e}")
        sys.exit(1)

def extract_file(zip_path, extract_to):
    print(f"Extracting {zip_path} to {extract_to}...")
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)
        
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            files = zip_ref.namelist()
            total_files = len(files)
            for idx, file in enumerate(files, 1):
                zip_ref.extract(file, extract_to)
                if idx % 100 == 0 or idx == total_files:
                    percent = (idx / total_files) * 100
                    sys.stdout.write(f"\rExtracting files: {percent:.2f}% ({idx}/{total_files})")
                    sys.stdout.flush()
        print("\nExtraction completed successfully!")
    except Exception as e:
        print(f"\nError extracting file: {e}")
        sys.exit(1)

def main():
    download_url = "https://carla-releases.b-cdn.net/Windows/CARLA_0.9.16.zip"
    dest_dir = "D:\\"
    zip_path = os.path.join(dest_dir, "CARLA_0.9.16.zip")
    extract_to = "D:\\CARLA_0.9.16"
    
    # 1. Download
    if not os.path.exists(zip_path):
        download_file(download_url, zip_path)
    else:
        print(f"Zip file already exists at {zip_path}, skipping download.")
        
    # 2. Extract
    extract_file(zip_path, extract_to)
    
    # Clean up zip file to save disk space
    print("Cleaning up temporary zip file...")
    try:
        os.remove(zip_path)
        print("Zip file removed successfully.")
    except Exception as e:
        print(f"Could not remove zip file: {e}")

if __name__ == "__main__":
    main()
