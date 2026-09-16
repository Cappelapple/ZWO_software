import os
import time
from datetime import datetime
import zwoasi as asi
from astropy.io import fits
import numpy as np
from tqdm import tqdm

# 1. Initialize ZWO Library with a robust directory locator
env_filename = os.path.join(os.path.dirname(__file__), 'ASICamera2.dll')
if not os.path.exists(env_filename):
    # Fallback to local working directory pointer if needed
    env_filename = './ASICamera2.dll'

asi.init(env_filename)
camera = asi.Camera(0)

# Configure Core Hardware Profiles Once
camera.set_image_type(asi.ASI_IMG_RAW16) # Locking in high-precision 16-bit
camera.set_control_value(asi.ASI_GAIN, 120)  # Unity Gain

# ==================================================================
# HARDCODING ULTRA-SHORT EXPOSURE & COMPACT ROI
# 500 microseconds = 0.0005 seconds (0.5 ms)
# ==================================================================
EXPOSURE_US = 500  
camera.set_control_value(asi.ASI_EXPOSURE, EXPOSURE_US)

# Shrunk to 1000x1000 for maximum frame rate transmission
max_width = camera.get_camera_property()['MaxWidth']    
max_height = camera.get_camera_property()['MaxHeight']  
ROI_WIDTH, ROI_HEIGHT = 1000, 1000
start_x = (max_width - ROI_WIDTH) // 2   
start_y = (max_height - ROI_HEIGHT) // 2 
camera.set_roi(start_x=start_x, start_y=start_y, width=ROI_WIDTH, height=ROI_HEIGHT)
# ==================================================================

print("==================================================================")
print(f"🔬 FLEXIBLE SPEED-OPTIMIZED RPOC CONSOLE ONLINE 🔬")
print("==================================================================")

# Interactive temperature configuration
try:
    user_temp = input("Enter target cooling temperature in °C (Default is -10): ").strip()
    TARGET_TEMP_C = int(user_temp) if user_temp else -10
except ValueError:
    TARGET_TEMP_C = -10

# Engage the cooler with the user's custom set-point safely using native control values
camera.set_control_value(asi.ASI_COOLER_ON, 1)
camera.set_control_value(asi.ASI_TARGET_TEMP, TARGET_TEMP_C)
print("Cooling engine active in background. Proceeding to console menu...")

def get_current_temp():
    current_temp = camera.get_control_value(asi.ASI_TEMPERATURE)[0] / 10.0
    cooler_power = camera.get_control_value(asi.ASI_COOLER_POWER_PERC)[0]
    return current_temp, cooler_power

# 3. MAIN CONSOLE LOOP
while True:
    current_temp, cooler_power = get_current_temp()
    
    print("\n======================= LAB MENU =======================")
    print(f"❄️  [TEC Monitor] Temp: {current_temp}°C / Target: {TARGET_TEMP_C}°C | Power: {cooler_power}%")
    print(f"📏 Active Sensor Area: {ROI_WIDTH}x{ROI_HEIGHT} pixels (High-Speed Mode)")
    print(f"⏱️  Hardcoded Shutter : {EXPOSURE_US} µs (0.0005s)")
    print("--------------------------------------------------------")
    print(" [1] Run Standard Monitoring Sequence (5s interval)")
    print(" [2] Run ULTRA HIGH-SPEED STREAM TRIAL (Continuous Video Mode)")
    print(" [3] SHUTDOWN SYSTEM SAFELY")
    print("========================================================")
    
    choice = input("Select a menu option (1-3): ").strip()
    
    if choice == "1":
        INTERVAL_SECONDS = 5
        TOTAL_MINUTES = 2
        TOTAL_FRAMES = int((TOTAL_MINUTES * 60) / INTERVAL_SECONDS)
        output_folder = f"RPOC_Trial_{datetime.now().strftime('%H%M%S')}"
        os.makedirs(output_folder, exist_ok=True)
        
        print(f"\n🚀 Starting sequence! Folder: {output_folder}")
        start_time = time.time()
        for frame_idx in range(TOTAL_FRAMES):
            frame_num = frame_idx + 1
            print(f"  Frame {frame_num}/{TOTAL_FRAMES}...")
            raw_image = camera.capture()
            fits.PrimaryHDU(raw_image).writeto(f"{output_folder}/cell_frame_{frame_num:04d}.fits", overwrite=True)
            if frame_num < TOTAL_FRAMES:
                time.sleep(INTERVAL_SECONDS - (EXPOSURE_US / 1000000.0))
        print("\n✅ Trial complete!")
        
    elif choice == "2":
        # Temporary bypass check for bench-testing warm hardware safely
        current_temp, _ = get_current_temp()
        if current_temp > (TARGET_TEMP_C + 5.0): # Expanded window slightly for testing convenience
            print(f"\n⚠️  NOTICE: Sensor is currently warm ({current_temp}°C).")
            proceed = input("Proceed with speed calibration run anyway? (y/n): ").strip().lower()
            if proceed != 'y':
                continue
            
        try:
            custom_mins = float(input("Enter total run time in minutes: "))
            custom_int = float(input("Enter frame interval in seconds (e.g., 0.02 for 50 FPS): "))
            total_f = int((custom_mins * 60) / custom_int)
            
            output_folder = f"RPOC_MaxSpeedRun_{datetime.now().strftime('%H%M%S')}"
            ram_buffer = []
            
            print(f"\n🚀 Booting hardware video engine stream...")
            camera.start_video_capture()
            time.sleep(0.5)
            
            print(f"Streaming data tokens directly to RAM... Please wait.")
            capture_start_perf = time.perf_counter()
            timeout_ms = 500 
            
            for f in range(total_f):
                raw_image = camera.get_video_data(timeout=timeout_ms)
                ram_buffer.append(raw_image)
                
                # High-speed pacing math
                elapsed_so_far = time.perf_counter() - capture_start_perf
                expected_time_elapsed = (f + 1) * custom_int
                time_lag = expected_time_elapsed - elapsed_so_far
                
                if time_lag > 0:
                    time.sleep(time_lag)
            
            capture_end_perf = time.perf_counter()
            camera.stop_video_capture()
            
            total_capture_duration = capture_end_perf - capture_start_perf
            avg_frame_download_time = (total_capture_duration / total_f) * 1000
            
            print(f"\n⚡ STREAM PHASE COMPLETE ⚡")
            print(f"  -> Target Run Time: {custom_mins * 60} seconds")
            print(f"  -> Actual Run Time: {round(total_capture_duration, 3)} seconds")
            print(f"  -> Avg Cycle Speed: {round(avg_frame_download_time, 1)} milliseconds per frame")
            print("-" * 50)
            print(f"Beginning batch disk-writing phase...")
            
            os.makedirs(output_folder, exist_ok=True)
            disk_start_perf = time.perf_counter()
            
            for idx, stored_frame in enumerate(tqdm(ram_buffer, desc="Writing to Hard Drive", unit="frame")):
                filename = f"{output_folder}/speed_frame_{idx+1:04d}.fits"
                fits.PrimaryHDU(stored_frame).writeto(filename, overwrite=True)
                
            disk_end_perf = time.perf_counter()
            total_disk_duration = disk_end_perf - disk_start_perf
            
            print(f"\n💾 DISK SAVE PHASE COMPLETE 💾")
            print(f"  -> Total Disk Write Time: {round(total_disk_duration, 2)} seconds")
            print("========================================================")
            
        except ValueError:
            print("Invalid parameters.")
            try: camera.stop_video_capture()
            except: pass

    elif choice == "3":
        print("\nDisengaging thermoelectric cooler power...")
        camera.set_control_value(asi.ASI_COOLER_ON, 0)
        camera.close()
        print("System offline.")
        break