import os
import time
from datetime import datetime
import zwoasi as asi
from astropy.io import fits
import numpy as np

# 1. Initialize ZWO Library
env_filename = './ASICamera2.dll'
asi.init(env_filename)

camera = asi.Camera(0)
print("==================================================================")
print(f"🔬 CUSTOM RPOC CELLULAR IMAGING SYSTEM ONLINE 🔬")
print(f"Hardware: {camera.get_camera_property()['Name']}")
print("==================================================================")

# 2. Setup Data Directory
output_folder = "RPOC_Cell_Data"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 3. THERMOELECTRIC COOLING MANAGEMENT (New Feature)
TARGET_TEMP_C = -10  # Standard scientific target temperature in Celsius

print(f"Initializing Thermoelectric Cooler (TEC)...")
camera.set_control_value(asi.ASI_COOLER_ON, 1)  # Turn cooler hardware ON
camera.set_control_value(asi.ASI_TARGET_TEMP, TARGET_TEMP_C)  # Set target

print(f"Waiting for sensor to cool down to {TARGET_TEMP_C}°C to eliminate dark current...")

# Temperature monitoring loop
while True:
    # ZWO returns temperature scaled by 10 (e.g., 250 means 25.0°C)
    current_temp = camera.get_control_value(asi.ASI_TEMPERATURE)[0] / 10.0
    cooler_power = camera.get_control_value(asi.ASI_COOLER_POWER_PERC)[0]
    
    print(f" -> Current Temp: {current_temp}°C | Cooler Power: {cooler_power}%", end="\r")
    
    # Once we get within 1 degree of our target, break the loop and start imaging
    if current_temp <= (TARGET_TEMP_C + 1.0):
        print(f"\nTarget temperature reached! Stabilized at {current_temp}°C.")
        break
        
    time.sleep(2)  # Check temperature every 2 seconds
print("==================================================================\n")

# 4. HIGH-RESOLUTION & HIGH-SPEED CONFIGURATION
camera.set_image_type(asi.ASI_IMG_RAW16)
camera.set_control_value(asi.ASI_GAIN, 120)  # Unity Gain for lowest read noise

# Exposure Interval (50 milliseconds)
EXPOSURE_MS = 50  
exposure_time_us = EXPOSURE_MS * 1000
camera.set_control_value(asi.ASI_EXPOSURE, exposure_time_us)

TOTAL_FRAMES = 5  
TIME_BETWEEN_FRAMES = 0.2  

# 5. Experimental Burst Capture Loop
for i in range(TOTAL_FRAMES):
    frame_number = i + 1
    
    raw_image = camera.capture()
    max_pixel = np.max(raw_image)
    avg_pixel = np.mean(raw_image)
    
    print(f"Frame {frame_number} captured -> Peak Intensity: {max_pixel} | Avg: {round(avg_pixel, 1)}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{output_folder}/cell_rpoc_{timestamp}_frame_{frame_number}.fits"
    
    hdu = fits.PrimaryHDU(raw_image)
    hdu.writeto(filename, overwrite=True)
    
    if frame_number < TOTAL_FRAMES:
        time.sleep(TIME_BETWEEN_FRAMES)

print("\n==================================================================")
print("✅ EXPERIMENTAL BURST COMPLETE: Data cached under active cooling.")
print("==================================================================")

# When you finish your lab day, it's good practice to turn off the cooler 
# so it doesn't stay running indefinitely.
camera.set_control_value(asi.ASI_COOLER_ON, 0)
camera.close()
