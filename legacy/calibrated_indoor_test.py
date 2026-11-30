import os
import time
import zwoasi as asi
from astropy.io import fits

# 1. Initialize ZWO
env_filename = './ASICamera2.dll'
asi.init(env_filename)

camera = asi.Camera(0)
print("=========================================")
print(f"Calibrating Exposure for: {camera.get_camera_property()['Name']}")

# Set to 16-bit mode
camera.set_image_type(asi.ASI_IMG_RAW16)

# DROPPING EXPOSURE FOR INDOOR/AMBIENT LIGHT
# 5000 microseconds = 0.005 seconds (5 milliseconds)
exposure_time_us = 5000 
camera.set_control_value(asi.ASI_EXPOSURE, exposure_time_us)

# Set Gain to 0 (lowest sensitivity) to prevent indoor saturation
camera.set_control_value(asi.ASI_GAIN, 0)

print(f"Triggering ultra-short exposure ({exposure_time_us / 1000000}s)...")
raw_image = camera.capture()

# Save the calibrated frame
filename = "calibrated_indoor_test.fits"
hdu = fits.PrimaryHDU(raw_image)
hdu.writeto(filename, overwrite=True)

print(f"Saved: '{filename}'")
print("=========================================")
camera.close()