import os
import time
from datetime import datetime
import zwoasi as asi
from astropy.io import fits
import numpy as np
from tqdm import tqdm

# 1. Initialize ZWO Library
env_filename = './ASICamera2.dll'
asi.init(env_filename)

camera = asi.Camera(0)

# Configure Core Hardware Profiles Once
camera.set_image_type(asi.ASI_IMG_RAW16)
camera.set_control_value(asi.ASI_GAIN, 120)  # Unity Gain
EXPOSURE_MS = 50  
camera.set_control_value(asi.ASI_EXPOSURE, EXPOSURE_MS * 1000)

# Center ROI Crop Box to minimize transmission overhead
max_width = camera.get_camera_property()['MaxWidth']    
max_height = camera.get_camera_property()['MaxHeight']  
ROI_WIDTH, ROI_HEIGHT = 2000, 2000
start_x = (max_width - ROI_WIDTH) // 2   
start_y = (max_height - ROI_HEIGHT) // 2 
camera.set_roi(start_x=start_x, start_y=start_y, width=ROI_WIDTH, height=ROI_HEIGHT)

# 2. ENGAGE PERMANENT COOLING
TARGET_TEMP_C = -10
camera.set_control_value(asi.ASI_COOLER_ON, 1)
camera.set_control_value(asi.ASI_TARGET_TEMP, TARGET_TEMP_C)

def check_and_hold_temp():
    current_temp = camera.get_control_value(asi.ASI_TEMPERATURE)[0] / 10.0
    cooler_power = camera.get_control_value(asi.ASI_COOLER_POWER_PERC)[0]
    print(f"❄️  [TEC Status] Temp: {current_temp}°C | Cooler Power: {cooler_power}%")
    return current_temp

print("==================================================================")
print(f"⏱️ BENCHMARK-ENABLED HIGH-SPEED RPOC CONSOLE ONLINE ⏱️")
print("==================================================================")
print("Bringing sensor down to operational temperature...")
while True:
    temp = check_and_hold_temp()
    if temp <= (TARGET_TEMP_C + 1.0):
        print("✅ Temperature locked and stabilized!")
        break
    time.sleep(3)

# 3. MAIN CONSOLE LOOP
while True:
    print("\n======================= LAB MENU =======================")
    check_and_hold_temp()
    print(f"📏 Active Sensor Area: {ROI_WIDTH}x{ROI_HEIGHT} pixels")
    print("--------------------------------------------------------")
    print(" [1] Run Standard Monitoring Sequence (5s interval)")
    print(" [2] Run ULTRA HIGH-SPEED TRIAL (RAM Buffered with Timer)")
    print(" [3] SHUTDOWN SYSTEM SAFELY")
    print("========================================================")
    
    choice = input("Select a menu option (1-3): ").strip()
    
    if choice == "1":
        # Standard monitoring block
        INTERVAL_SECONDS = 5
        TOTAL_MINUTES = 2
        TOTAL_FRAMES = int((TOTAL_MINUTES * 60) / INTERVAL_SECONDS)
        output_folder = f"RPOC_Trial_{datetime.now().strftime('%H%M%S')}"
        os.makedirs(output_folder, exist_ok=True)
        
        print(f"\n🚀 Starting sequence! Folder: {output_folder}")
        start_time = time.time()
        for frame_idx in range(TOTAL_FRAMES):
            frame_num = frame_idx + 1
            elapsed = time.time() - start_time
            print(f"  [{int(elapsed//60):02d}m:{int(elapsed%60):02d}s] Frame {frame_num}/{TOTAL_FRAMES}...")
            raw_image = camera.capture()
            fits.PrimaryHDU(raw_image).writeto(f"{output_folder}/cell_frame_{frame_num:04d}.fits", overwrite=True)
            if frame_num < TOTAL_FRAMES:
                time.sleep(INTERVAL_SECONDS - (EXPOSURE_MS / 1000.0))
        print("\n✅ Trial complete!")
        
    elif choice == "2":
        # --- OPTION 2: RAM BUFFERED WITH HIGH-PRECISION TIMERS ---
        try:
            custom_mins = float(input("Enter total run time in minutes: "))
            custom_int = float(input("Enter frame interval in seconds (e.g., 0.1): "))
            total_f = int((custom_mins * 60) / custom_int)
            
            output_folder = f"RPOC_TimedRun_{datetime.now().strftime('%H%M%S')}"
            ram_buffer = []
            
            print(f"\n🚀 Launching capture block directly to RAM...")
            
            # Start global stopwatch for the capture phase
            capture_start_perf = time.perf_counter()
            
            for f in range(total_f):
                # Snap directly to memory
                raw_image = camera.capture()
                ram_buffer.append(raw_image)
                
                # Dynamic pacing arithmetic
                elapsed_so_far = time.perf_counter() - capture_start_perf
                expected_time_elapsed = (f + 1) * custom_int
                time_lag = expected_time_elapsed - elapsed_so_far
                
                if time_lag > 0:
                    time.sleep(time_lag)
                    
            capture_end_perf = time.perf_counter()
            total_capture_duration = capture_end_perf - capture_start_perf
            avg_frame_download_time = (total_capture_duration / total_f) * 1000 # convert to ms
            
            print(f"\n⚡ CAPTURE PHASE COMPLETE ⚡")
            print(f"  -> Target Run Time: {custom_mins * 60} seconds")
            print(f"  -> Actual Run Time: {round(total_capture_duration, 3)} seconds")
            print(f"  -> Avg Cycle Speed: {round(avg_frame_download_time, 1)} milliseconds per frame")
            print("-" * 50)
            print(f"Beginning batch disk-writing phase...")
            
            os.makedirs(output_folder, exist_ok=True)
            
            # Start stopwatch for the hard drive save phase
            disk_start_perf = time.perf_counter()
            
            for idx, stored_frame in enumerate(tqdm(ram_buffer, desc="Writing to Hard Drive", unit="frame")):
                filename = f"{output_folder}/speed_frame_{idx+1:04d}.fits"
                fits.PrimaryHDU(stored_frame).writeto(filename, overwrite=True)
                
            disk_end_perf = time.perf_counter()
            total_disk_duration = disk_end_perf - disk_start_perf
            
            print(f"\n💾 DISK SAVE PHASE COMPLETE 💾")
            print(f"  -> Saved {len(ram_buffer)} total files to local disk storage.")
            print(f"  -> Total Disk Write Time: {round(total_disk_duration, 2)} seconds")
            print(f"  -> Avg Storage Speed    : {round((total_disk_duration / total_f) * 1000, 1)} ms per file")
            print("========================================================")
            
        except ValueError:
            print("Invalid numeric parameters.")

    elif choice == "3":
        print("\nDisengaging thermoelectric cooler power...")
        camera.set_control_value(asi.ASI_COOLER_ON, 0)
        camera.close()
        print("System offline.")
        break