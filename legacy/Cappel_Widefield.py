import os
import sys
import time
from datetime import datetime
import numpy as np

# Core GUI components
from PyQt6.QtCore import QThread, pyqtSignal, QObject, QTimer, Qt
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton, 
                             QLabel, QLineEdit, QVBoxLayout, QHBoxLayout, 
                             QComboBox, QMessageBox, QFileDialog, QProgressBar, QFrame,
                             QGridLayout, QCheckBox, QScrollArea)
import pyqtgraph as pg

# Scientific hardware and storage components
import zwoasi as asi
from astropy.io import fits
import tifffile as tiff

# Initialize ZWO SDK Library globally
env_filename = os.path.join(os.path.dirname(__file__), 'ASICamera2.dll')
if not os.path.exists(env_filename):
    env_filename = './ASICamera2.dll'
try:
    asi.init(env_filename)
except Exception as e:
    print(f"ZWO SDK Init Warning: {e}")


class CameraWorker(QObject):
    """Handles all hardware interactions on a dedicated background thread."""
    temp_updated = pyqtSignal(float, int) 
    status_updated = pyqtSignal(str, int) 
    frame_ready = pyqtSignal(np.ndarray) 
    gain_auto_updated = pyqtSignal(int) 
    capture_complete = pyqtSignal(float, float, int, str) 
    error_occurred = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.camera = None
        self.target_temp = -10
        self.is_previewing = False
        self.gain_mode_auto = False
        self.manual_gain_val = 120
        self.current_width = 2048
        self.current_height = 2048
        self.current_bit_depth = 8  
        
    def connect_camera(self):
        """Initializes connection to the physical ZWO device head via software request."""
        try:
            if self.camera is not None:
                try: self.close_hardware()
                except: pass
                
            self.camera = asi.Camera(0)
            
            self.current_bit_depth = 8
            self.camera.set_image_type(asi.ASI_IMG_RAW8)
            self.camera.set_control_value(asi.ASI_GAIN, 120) 
            self.camera.set_control_value(asi.ASI_EXPOSURE, 500) 
            self.camera.set_control_value(asi.ASI_BANDWIDTHOVERLOAD, 100) 
            
            self.apply_roi_settings(2048, 2048, 1, 8)
            self.status_updated.emit("Hardware Link Secured Successfully.", 0)
        except Exception as e:
            self.error_occurred.emit(f"Hardware Connection Failed: {str(e)}")

    def apply_roi_settings(self, width, height, binning, bit_depth):
        """Safely mutates the hardware crop registers, bit depth, and shapes data streams."""
        if not self.camera: return
        
        was_previewing = self.is_previewing
        if was_previewing: 
            self.stop_preview_loop()

        try:
            props = self.camera.get_camera_property()
            self.current_bit_depth = bit_depth
            
            if bit_depth == 8:
                self.camera.set_image_type(asi.ASI_IMG_RAW8)
                width = (width // 32) * 32
                height = (height // 32) * 32
            else:
                self.camera.set_image_type(asi.ASI_IMG_RAW16)
                width = (width // 8) * 8
                height = (height // 8) * 8
            
            start_x = (props['MaxWidth'] // binning - width) // 2
            start_y = (props['MaxHeight'] // binning - height) // 2
            
            self.camera.set_roi(start_x=start_x, start_y=start_y, width=width, height=height, bins=binning)
            
            self.current_width = width
            self.current_height = height
            self.status_updated.emit(f"Configuration Locked: {width}x{height} ({bit_depth}-bit, Bin {binning}x)", 0)
        except Exception as e:
            self.error_occurred.emit(f"Hardware Adjustment Rejected: {str(e)}")
            
        if was_previewing: 
            self.start_preview_loop()

    def update_hardware_parameters(self, target_temp, exposure_seconds, auto_gain, manual_gain):
        if not self.camera: return
        try:
            self.target_temp = target_temp
            self.camera.set_control_value(asi.ASI_COOLER_ON, 1)
            self.camera.set_control_value(asi.ASI_TARGET_TEMP, self.target_temp)
            self.camera.set_control_value(asi.ASI_EXPOSURE, int(exposure_seconds * 1000000))
            
            self.gain_mode_auto = auto_gain
            self.manual_gain_val = manual_gain
            
            if not self.is_previewing and not self.gain_mode_auto:
                self.camera.set_control_value(asi.ASI_GAIN, self.manual_gain_val)
        except:
            pass

    def poll_temperature(self):
        if not self.camera: return
        try:
            raw_temp = self.camera.get_control_value(asi.ASI_TEMPERATURE)[0] / 10.0
            power = self.camera.get_control_value(asi.ASI_COOLER_POWER_PERC)[0]
            self.temp_updated.emit(raw_temp, power)
        except:
            pass

    def start_preview_loop(self):
        if not self.camera or self.is_previewing: return
        self.is_previewing = True
        try:
            self.camera.start_video_capture()
            QTimer.singleShot(10, self._capture_preview_frame)
        except Exception as e:
            self.error_occurred.emit(f"Preview Engine Fail: {e}")

    def _capture_preview_frame(self):
        if not self.is_previewing or not self.camera: return
        try:
            raw_bytes = self.camera.get_video_data(timeout=200)
            
            dtype_target = np.uint8 if self.current_bit_depth == 8 else np.uint16
            raw_frame = np.frombuffer(raw_bytes, dtype=dtype_target).reshape((self.current_height, self.current_width))
            
            if self.gain_mode_auto:
                mean_brightness = np.mean(raw_frame)
                current_gain = self.camera.get_control_value(asi.ASI_GAIN)[0]
                
                min_bright = 70 if self.current_bit_depth == 8 else 18000
                max_bright = 140 if self.current_bit_depth == 8 else 35000
                
                if mean_brightness < min_bright and current_gain < 280:
                    current_gain += 15
                    self.camera.set_control_value(asi.ASI_GAIN, current_gain)
                    self.gain_auto_updated.emit(current_gain)
                elif mean_brightness > max_bright and current_gain > 0:
                    current_gain -= 15
                    self.camera.set_control_value(asi.ASI_GAIN, max(0, current_gain))
                    self.gain_auto_updated.emit(current_gain)
            else:
                self.camera.set_control_value(asi.ASI_GAIN, self.manual_gain_val)

            self.frame_ready.emit(raw_frame)
            QTimer.singleShot(5, self._capture_preview_frame)
        except Exception:
            QTimer.singleShot(10, self._capture_preview_frame)

    def stop_preview_loop(self):
        self.is_previewing = False
        try:
            self.camera.stop_video_capture()
            time.sleep(0.2)
        except:
            pass

    def run_high_speed_stream(self, total_frames, interval_seconds, root_dir, trial_name, file_format, exposure_seconds, avg_factor):
        self.stop_preview_loop()
        if not self.camera:
            self.error_occurred.emit("Camera not initialized.")
            return
            
        try:
            # Scale up total frames acquired to fulfill the averaged frame quota requested by user
            hardware_total_frames = int(total_frames * avg_factor)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            folder_name = f"{trial_name}_{timestamp}"
            full_output_path = os.path.join(root_dir, folder_name)
            ram_buffer = []
            
            self.status_updated.emit("Locking hardware priority registers...", 5)
            self.camera.set_control_value(asi.ASI_EXPOSURE, int(exposure_seconds * 1000000))
            self.camera.start_video_capture()
            time.sleep(0.2)
            
            dtype_target = np.uint8 if self.current_bit_depth == 8 else np.uint16
            capture_start = time.perf_counter()
            
            while len(ram_buffer) < hardware_total_frames:
                try:
                    raw_bytes = self.camera.get_video_data(timeout=100)
                    raw_frame = np.frombuffer(raw_bytes, dtype=dtype_target).reshape((self.current_height, self.current_width))
                    ram_buffer.append(raw_frame)
                    
                    f_count = len(ram_buffer)
                    if f_count % max(1, hardware_total_frames // 10) == 0:
                        self.frame_ready.emit(raw_frame)
                        percent = int((f_count / hardware_total_frames) * 70) + 5 
                        self.status_updated.emit(f"BURST ACTIVE: Cached {f_count}/{hardware_total_frames} frames...", percent)
                except Exception:
                    continue
                    
            capture_end = time.perf_counter()
            self.camera.stop_video_capture()
            
            actual_duration = capture_end - capture_start
            
            # --- HIGH PERFORMANCE IN-RAM TEMPORAL AVERAGING BLOCK ---
            if avg_factor > 1:
                self.status_updated.emit("Blending temporal frames in RAM...", 75)
                raw_stack = np.stack(ram_buffer, axis=0) # Shape: (hardware_total_frames, H, W)
                
                # Reshape to separate into distinct blocks of N frames to average over
                reshaped_stack = raw_stack.reshape(int(total_frames), int(avg_factor), self.current_height, self.current_width)
                
                # Perform continuous localized mean down to correct structural bit sizing array
                averaged_stack = np.mean(reshaped_stack, axis=1).astype(dtype_target)
                
                # Re-compile raw_buffer sequence from processed data slice array
                ram_buffer = [averaged_stack[i] for i in range(total_frames)]
            
            avg_speed_ms = (actual_duration / hardware_total_frames) * 1000
            
            self.status_updated.emit("Allocating disk vectors...", 80)
            os.makedirs(full_output_path, exist_ok=True)
            
            self.status_updated.emit("Batch streaming files out of RAM...", 88)
            if file_format == "FITS Individual Files":
                for idx, frame in enumerate(ram_buffer):
                    fits.PrimaryHDU(frame).writeto(f"{full_output_path}/frame_{idx+1:04d}.fits", overwrite=True)
            else:
                stack_block = np.stack(ram_buffer, axis=0).astype(dtype_target)
                tiff.imwrite(f"{full_output_path}/{trial_name}_ImageJ_Stack.tif", stack_block, imagej=True)
                
            self.status_updated.emit("Generating metadata files...", 95)
            metadata = {
                "Experiment_Timestamp": timestamp,
                "Trial_Name_Id": trial_name,
                "Final_Saved_Frames": total_frames,
                "Averaging_Factor_N": avg_factor,
                "Total_Hardware_Acquired_Frames": hardware_total_frames,
                "Actual_Burst_Duration_Secs": round(actual_duration, 3),
                "Effective_Saved_FPS": round(total_frames / actual_duration, 2),
                "Hardware_Acquisition_FPS": round(hardware_total_frames / actual_duration, 2),
                "Avg_Hardware_Readout_ms": round(avg_speed_ms, 2),
                "Hardware_Exposure_Secs": exposure_seconds,
                "Configured_Bit_Depth": self.current_bit_depth
            }
            with open(f"{full_output_path}/experimental_metadata.txt", "w") as f_meta:
                for key, val in metadata.items():
                    f_meta.write(f"{key}: {val}\n")
                    
            self.status_updated.emit("Trial archived cleanly!", 100)
            self.capture_complete.emit(actual_duration, avg_speed_ms, total_frames, full_output_path)
            self.start_preview_loop()
            
        except Exception as e:
            try: self.camera.stop_video_capture()
            except: pass
            self.status_updated.emit("Data collection crashed.", 0)
            self.error_occurred.emit(f"Stream interrupted: {str(e)}")

    def close_hardware(self):
        if self.camera:
            try:
                self.camera.set_control_value(asi.ASI_COOLER_ON, 0)
                self.camera.stop_video_capture()
            except: pass
            self.camera.close()
            self.camera = None
            self.is_previewing = False


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cappel-Widefield - Professional High-Speed Workspace")
        self.resize(1400, 850)
        self.setMinimumSize(1100, 750) 
        
        self.dark_theme = """
            QMainWindow { background-color: #121212; }
            QScrollArea { border: none; background-color: transparent; }
            QWidget#scroll_content { background-color: transparent; }
            QLabel { font-size: 12px; color: #e0e0e0; }
            QLineEdit, QComboBox { background-color: #1e1e1e; color: #ffffff; border: 1px solid #3d3d3d; border-radius: 4px; padding: 4px; }
            QFrame#telemetry_card { background-color: #16222a; border-radius: 6px; padding: 10px; border: 1px solid #2b7a78; }
            QFrame#status_card { background-color: #1e1e1e; border: 1px solid #3d3d3d; border-radius: 6px; padding: 12px; }
            QFrame#diagnostic_card { background-color: #1c1c1c; border-radius: 6px; padding: 10px; border: 1px solid #3d3d3d; }
            QProgressBar { border: 1px solid #3d3d3d; border-radius: 4px; text-align: center; background-color: #121212; color: #ffffff; height: 20px; font-weight: bold; }
            QProgressBar::chunk { background-color: #3aafa9; }
            QPushButton { background-color: #2a2a2a; color: #e0e0e0; border: 1px solid #3d3d3d; border-radius: 4px; font-weight: bold; padding: 6px; }
            QPushButton#btn_run { background-color: #3aafa9; color: #121212; font-weight: bold; padding: 12px; font-size: 13px; border: none; }
            QPushButton#btn_connect { background-color: #2b7a78; color: white; font-weight: bold; padding: 8px; border: none; border-radius: 4px;}
        """
        
        self.light_theme = """
            QMainWindow { background-color: #f4f6f9; }
            QScrollArea { border: none; background-color: transparent; }
            QWidget#scroll_content { background-color: transparent; }
            QLabel { font-size: 12px; color: #222222; }
            QLineEdit, QComboBox { background-color: #ffffff; color: #222222; border: 1px solid #ccd1d9; border-radius: 4px; padding: 4px; }
            QFrame#telemetry_card { background-color: #d1e1eb; border-radius: 6px; padding: 10px; border: 1px solid #a3c1ad; }
            QFrame#status_card { background-color: #ffffff; border: 1px solid #dcdcdc; border-radius: 6px; padding: 12px; }
            QFrame#diagnostic_card { background-color: #eaeaea; border-radius: 6px; padding: 10px; border: 1px solid #ccd1d9; }
            QProgressBar { border: 1px solid #ccd1d9; border-radius: 4px; text-align: center; background-color: #e6ebf0; color: #222222; height: 20px; font-weight: bold; }
            QProgressBar::chunk { background-color: #2b7a78; }
            QPushButton { background-color: #e0e0e0; color: #222222; border: 1px solid #ccd1d9; border-radius: 4px; font-weight: bold; padding: 6px; }
            QPushButton#btn_run { background-color: #2b7a78; color: white; font-weight: bold; padding: 12px; font-size: 13px; border: none; }
            QPushButton#btn_connect { background-color: #1f5f5d; color: white; font-weight: bold; padding: 8px; border: none; border-radius: 4px;}
        """
        
        self.current_sensor_temp = 20.0
        
        self.hardware_thread = QThread()
        self.worker = CameraWorker()
        self.worker.moveToThread(self.hardware_thread)
        
        self.worker.temp_updated.connect(self.display_temp)
        self.worker.status_updated.connect(self.update_collection_status)
        self.worker.frame_ready.connect(self.update_live_viewport) 
        self.worker.gain_auto_updated.connect(self.update_auto_gain_box_value)
        self.worker.capture_complete.connect(self.display_run_results)
        self.worker.error_occurred.connect(self.handle_runtime_hardware_error)
        
        self.hardware_thread.start()
        self.init_ui()
        
        self.cmb_theme.setCurrentText("Dark Theme Workspace")
        self.toggle_interface_theme()
        
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self.sync_parameters_and_poll)
        self.ui_timer.start(1000)

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        outer_layout = QHBoxLayout(main_widget)
        outer_layout.setContentsMargins(15, 15, 15, 15)
        outer_layout.setSpacing(15)
        
        # ================= LEFT PANEL CONTROLS (WRAPPED IN SCROLL AREA) =================
        scroll_container = QScrollArea()
        scroll_container.setFixedWidth(335) 
        scroll_container.setWidgetResizable(True)
        scroll_container.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        scroll_content_widget = QWidget()
        scroll_content_widget.setObjectName("scroll_content")
        left_panel = QVBoxLayout(scroll_content_widget)
        left_panel.setContentsMargins(5, 5, 10, 5) 
        
        left_panel.addWidget(QLabel("<b>🔌 ENGINE POWER HUB</b>"))
        self.btn_connect = QPushButton("CONNECT CAMERA HARDWARE")
        self.btn_connect.setObjectName("btn_connect")
        self.btn_connect.clicked.connect(self.trigger_software_connection)
        left_panel.addWidget(self.btn_connect)
        
        # Telemetry Card
        self.telemetry_card = QFrame()
        self.telemetry_card.setObjectName("telemetry_card")
        tele_layout = QVBoxLayout(self.telemetry_card)
        tele_layout.addWidget(QLabel("<b>📡 LIVE HARDWARE TELEMETRY</b>"))
        self.lbl_temp = QLabel("Core Sensor Temp: Offline")
        self.lbl_power = QLabel("Cooler Power Draw: Offline")
        tele_layout.addWidget(self.lbl_temp)
        tele_layout.addWidget(self.lbl_power)
        left_panel.addWidget(self.telemetry_card)
        
        # Field of View Custom Input Sub-Matrix
        left_panel.addWidget(QLabel("<br><b>📐 FIELD OF VIEW (FOV) & REGION</b>"))
        fov_grid = QGridLayout()
        self.txt_width = QLineEdit("2048")
        self.txt_height = QLineEdit("2048")
        fov_grid.addWidget(QLabel("Width (px):"), 0, 0)
        fov_grid.addWidget(self.txt_width, 0, 1)
        fov_grid.addWidget(QLabel("Height (px):"), 1, 0)
        fov_grid.addWidget(self.txt_height, 1, 1)
        left_panel.addLayout(fov_grid)
        
        self.cmb_bit_depth = QComboBox()
        self.cmb_bit_depth.addItems(["8-bit Mode (Ultra-Fast Acquisition/Stream)", "16-bit Mode (High-Dynamic Precision)"])
        left_panel.addWidget(QLabel("Sensor Bit Depth Engine:"))
        left_panel.addWidget(self.cmb_bit_depth)
        
        self.cmb_binning = QComboBox()
        self.cmb_binning.addItems(["1x1 (Maximum Resolution)", "2x2 (High-Speed Sensitivity)", "4x4 (Draft Focus Mode)"])
        left_panel.addWidget(QLabel("Hardware Pixel Binning Matrix:"))
        left_panel.addWidget(self.cmb_binning)
        
        self.btn_apply_fov = QPushButton("🔄 APPLY CONFIGURATION")
        self.btn_apply_fov.setStyleSheet("background-color: #2a2a2a; color: #3aafa9; border: 1px solid #3d3d3d;")
        self.btn_apply_fov.clicked.connect(self.trigger_roi_hardware_update)
        left_panel.addWidget(self.btn_apply_fov)
        
        left_panel.addWidget(QLabel("<br><b>❄️ THERMOELECTRIC COOLING</b>"))
        self.txt_target_temp = QLineEdit("-10")
        left_panel.addWidget(QLabel("Set Target Temp (°C):"))
        left_panel.addWidget(self.txt_target_temp)
        
        left_panel.addWidget(QLabel("<br><b>📸 SHUTTER PROFILE CONFIG</b>"))
        self.txt_exposure = QLineEdit("0.0005") 
        left_panel.addWidget(QLabel("Exposure Time (Seconds):"))
        left_panel.addWidget(self.txt_exposure)
        
        left_panel.addWidget(QLabel("<br><b>🎛️ CMOS AMPLIFICATION REGISTER</b>"))
        self.chk_auto_gain = QCheckBox("Enable Real-Time Intelligent Auto-Gain")
        self.txt_gain = QLineEdit("120") 
        left_panel.addWidget(self.chk_auto_gain)
        left_panel.addWidget(QLabel("Manual Gain Value (0 - 400):"))
        left_panel.addWidget(self.txt_gain)
        self.chk_auto_gain.toggled.connect(lambda checked: self.txt_gain.setEnabled(not checked))
        
        left_panel.addWidget(QLabel("<br><b>🔬 KINETIC ASSAY PARAMETERS</b>"))
        self.txt_frames = QLineEdit("600") 
        self.txt_interval = QLineEdit("0.1")
        left_panel.addWidget(QLabel("Total Target Frames (Count):"))
        left_panel.addWidget(self.txt_frames)
        left_panel.addWidget(QLabel("Target Frame Interval (Seconds):"))
        left_panel.addWidget(self.txt_interval)
        
        # NEW HARDWARE TOGGLE: SNR Temporal Frame Averaging Selection Bar
        self.cmb_averaging = QComboBox()
        self.cmb_averaging.addItems(["No Averaging (Maximum FPS)", "2 Frames (1.4x Noise Drop)", "4 Frames (2.0x Noise Drop)", "8 Frames (2.8x Noise Drop)"])
        left_panel.addWidget(QLabel("Temporal Frame Averaging (SNR Booster):"))
        left_panel.addWidget(self.cmb_averaging)
        self.cmb_averaging.currentIndexChanged.connect(self.calculate_timeline_metrics)
        
        left_panel.addWidget(QLabel("<br><b>💾 FILE MANAGEMENT DIRECTORY</b>"))
        self.cmb_token = QComboBox()
        self.cmb_token.addItems(["KINETICS", "DARK_BACKGROUND", "BIAS_CALIBRATION", "FLAT_FIELD"])
        left_panel.addWidget(self.cmb_token)
        
        self.txt_trial_name = QLineEdit("Cell_Trial")
        left_panel.addWidget(self.txt_trial_name)
        
        dir_layout = QHBoxLayout()
        self.txt_save_path = QLineEdit(os.path.abspath("./Widefield_Data"))
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.clicked.connect(self.browse_output_directory)
        dir_layout.addWidget(self.txt_save_path)
        dir_layout.addWidget(self.btn_browse)
        left_panel.addLayout(dir_layout)
        
        self.cmb_format = QComboBox()
        self.cmb_format.addItems(["Multi-Page TIFF Stack (ImageJ Ready)", "FITS Individual Files"])
        left_panel.addWidget(self.cmb_format)
        
        # Estimators
        left_panel.addWidget(QLabel("<br><b>⏱️ EXPERIMENT METRIC ESTIMATOR</b>"))
        self.lbl_estimate = QLabel("Total Time: Calculating...")
        self.lbl_data_estimate = QLabel("Est. RAM Footprint: Waiting...")
        left_panel.addWidget(self.lbl_estimate)
        left_panel.addWidget(self.lbl_data_estimate)
        
        self.txt_frames.textChanged.connect(self.calculate_timeline_metrics)
        self.txt_interval.textChanged.connect(self.calculate_timeline_metrics)
        self.cmb_bit_depth.currentIndexChanged.connect(self.calculate_timeline_metrics)
        self.calculate_timeline_metrics()
        
        left_panel.addWidget(QLabel("<br><b>🎨 UI WORKSPACE STYLING</b>"))
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["Dark Theme Workspace", "Light Theme Workspace"])
        self.cmb_theme.currentIndexChanged.connect(self.toggle_interface_theme)
        left_panel.addWidget(self.cmb_theme)
        
        self.btn_run = QPushButton("⚡ TRIGGER HIGH-SPEED BURST")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.clicked.connect(self.start_experiment_run)
        left_panel.addWidget(QLabel("<br>"))
        left_panel.addWidget(self.btn_run)
        
        self.btn_shutdown = QPushButton("🛑 SHUTDOWN SYSTEM SAFELY")
        self.btn_shutdown.setStyleSheet("background-color: #721c24; color: white; font-weight: bold; padding: 8px; font-size: 11px; border: none;")
        self.btn_shutdown.clicked.connect(self.safe_shutdown_trigger)
        left_panel.addWidget(self.btn_shutdown)
        
        left_panel.addStretch()
        
        scroll_container.setWidget(scroll_content_widget)
        outer_layout.addWidget(scroll_container, stretch=0)
        
        # ================= RIGHT VISUALIZATION PANEL =================
        right_panel = QVBoxLayout()
        outer_layout.addLayout(right_panel, stretch=1)
        
        # Status Card Progress Panel
        self.status_card = QFrame()
        self.status_card.setObjectName("status_card")
        status_layout = QVBoxLayout(self.status_card)
        self.lbl_status_msg = QLabel("<b>System Engine Status:</b> Engine Idle / Click Connect")
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        status_layout.addWidget(self.lbl_status_msg)
        status_layout.addWidget(self.progress_bar)
        right_panel.addWidget(self.status_card)
        
        # Viewport Canvas
        right_panel.addWidget(QLabel("<b>📺 MICROSCOPE REAL-TIME IMAGE MATRIX FEED</b>"))
        
        self.view_canvas = pg.GraphicsLayoutWidget()
        self.view_plot = self.view_canvas.addPlot()
        self.image_item = pg.ImageItem() 
        self.view_plot.addItem(self.image_item)
        self.view_plot.setAspectLocked(True) 
        self.view_plot.invertY(True) 
        
        self.view_plot.hideAxis('left')
        self.view_plot.hideAxis('bottom')
        right_panel.addWidget(self.view_canvas, stretch=1)
        
        # Diagnostic Telemetry Card
        self.diagnostic_card = QFrame()
        self.diagnostic_card.setObjectName("diagnostic_card")
        diag_layout = QGridLayout(self.diagnostic_card)
        diag_layout.addWidget(QLabel("<b>📊 LATEST ACQUISITION TELEMETRY</b>"), 0, 0, 1, 2)
        
        self.lbl_diag_fps = QLabel("Acquisition Velocity: -- FPS")
        self.lbl_diag_time = QLabel("True Profile Clock: -- s")
        self.lbl_diag_readout = QLabel("Readout Delay: -- ms/frame")
        self.lbl_diag_path = QLabel("Output Folder Vector: None")
        self.lbl_diag_path.setWordWrap(True)
        
        diag_layout.addWidget(self.lbl_diag_fps, 1, 0)
        diag_layout.addWidget(self.lbl_diag_time, 1, 1)
        diag_layout.addWidget(self.lbl_diag_readout, 2, 0)
        diag_layout.addWidget(self.lbl_diag_path, 3, 0, 1, 2)
        right_panel.addWidget(self.diagnostic_card)

    def toggle_interface_theme(self):
        if self.cmb_theme.currentText() == "Dark Theme Workspace":
            self.setStyleSheet(self.dark_theme)
            self.view_canvas.setBackground('#1e1e1e')
            self.chk_auto_gain.setStyleSheet("color: #e0e0e0;")
        else:
            self.setStyleSheet(self.light_theme)
            self.view_canvas.setBackground('w')
            self.chk_auto_gain.setStyleSheet("color: #222222;")

    def trigger_software_connection(self):
        self.lbl_status_msg.setText("<b>System Engine Status:</b> Querying USB Bus...")
        self.btn_connect.setEnabled(False)
        self.btn_connect.setText("CONNECTING...")
        QTimer.singleShot(50, lambda: self.worker.connect_camera())
        QTimer.singleShot(200, lambda: self.worker.start_preview_loop())

    def update_live_viewport(self, frame_array):
        if self.cmb_bit_depth.currentIndex() == 0:
            pitted_frame = np.rot90(frame_array, -1)
        else:
            display_frame = (frame_array / 256).astype(np.uint8)
            pitted_frame = np.rot90(display_frame, -1)
        self.image_item.setImage(pitted_frame)

    def update_auto_gain_box_value(self, target_value):
        self.txt_gain.setText(str(target_value))

    def browse_output_directory(self):
        selected_directory = QFileDialog.getExistingDirectory(self, "Select Root Folder")
        if selected_directory:
            self.txt_save_path.setText(selected_directory)

    def calculate_timeline_metrics(self):
        try:
            frames = int(self.txt_frames.text().strip())
            interval = float(self.txt_interval.text().strip())
            
            # Extract current averaging index factor [1, 2, 4, 8]
            avg_factor = [1, 2, 4, 8][self.cmb_averaging.currentIndex()]
            total_seconds = (frames * avg_factor) * interval
            
            mins = int(total_seconds // 60)
            secs = int(total_seconds % 60)
            
            bytes_per_pixel = 1 if self.cmb_bit_depth.currentIndex() == 0 else 2
            w = int(self.txt_width.text().strip())
            h = int(self.txt_height.text().strip())
            
            # The RAM footprint grows to accommodate the temporary raw hardware buffer frames
            estimated_mb = ((frames * avg_factor) * (w * h * bytes_per_pixel)) / (1024 * 1024)
            
            self.lbl_estimate.setText(f"Est. Total Time: <b>{mins:02d}m:{secs:02d}s</b> ({round(total_seconds,1)}s)")
            self.lbl_data_estimate.setText(f"Est. RAM Footprint: <b>{round(estimated_mb, 1)} MB</b>")
        except ValueError:
            self.lbl_estimate.setText("Est. Total Time: Invalid inputs")
            self.lbl_data_estimate.setText("Est. RAM Footprint: Waiting...")

    def sync_parameters_and_poll(self):
        try:
            target_t = int(self.txt_target_temp.text().strip())
            exposure_seconds = float(self.txt_exposure.text().strip())
            auto_gain = self.chk_auto_gain.isChecked()
            manual_gain = int(self.txt_gain.text().strip())
            
            self.worker.update_hardware_parameters(target_t, exposure_seconds, auto_gain, manual_gain)
        except ValueError:
            pass
        self.worker.poll_temperature()

    def trigger_roi_hardware_update(self):
        try:
            w = int(self.txt_width.text().strip())
            h = int(self.txt_height.text().strip())
            b = [1, 2, 4][self.cmb_binning.currentIndex()]
            bit_mode = 8 if self.cmb_bit_depth.currentIndex() == 0 else 16
            
            if w <= 0 or h <= 0:
                QMessageBox.warning(self, "Parameter Range Fault", "Pixel count boundaries must be positive values.")
                return
                
            self.worker.apply_roi_settings(w, h, b, bit_mode)
        except ValueError:
            QMessageBox.critical(self, "Formatting Error", "Verify Width and Height settings are valid integer blocks.")

    def display_temp(self, current_temp, power):
        self.lbl_temp.setText(f"Core Sensor Temp: <b>{current_temp}°C</b>")
        self.lbl_power.setText(f"Cooler Power Draw: <b>{power}%</b>")
        self.current_sensor_temp = current_temp
        
        if self.btn_connect.text() == "CONNECTING...":
            self.btn_connect.setText("🟢 HARDWARE ONLINE")
            self.btn_connect.setStyleSheet("background-color: #1a5235; color: #e0e0e0; border: 1px solid #2b7a78;")

    def update_collection_status(self, text, percent_value):
        self.lbl_status_msg.setText(f"<b>System Engine Status:</b> {text}")
        self.progress_bar.setValue(percent_value)

    def handle_runtime_hardware_error(self, error_message):
        self.update_collection_status("Engine Error Encountered.", 0)
        QMessageBox.warning(self, "Hardware Alert Intercepted", error_message)
        
        self.btn_run.setEnabled(True)
        self.btn_run.setText("⚡ TRIGGER HIGH-SPEED BURST")
        self.btn_connect.setEnabled(True)
        self.btn_connect.setText("CONNECT CAMERA HARDWARE")
        self.btn_connect.setStyleSheet("")

    def start_experiment_run(self):
        try:
            frames = int(self.txt_frames.text().strip())
            interval = float(self.txt_interval.text().strip())
            exposure_seconds = float(self.txt_exposure.text().strip())
            
            token = self.cmb_token.currentText()
            custom_prefix = self.txt_trial_name.text().strip()
            trial_prefix = f"{token}_{custom_prefix}"
            root_dir = self.txt_save_path.text().strip()
            file_format = self.cmb_format.currentText()
            
            avg_factor = [1, 2, 4, 8][self.cmb_averaging.currentIndex()]
            
            if exposure_seconds >= interval:
                QMessageBox.critical(self, "Timing Interlock Violation", "Exposure must be shorter than frame interval.")
                return
                
            target_t = int(self.txt_target_temp.text().strip())
            if self.current_sensor_temp > (target_t + 2.0):
                reply = QMessageBox.question(
                    self, "Thermal Safety Warning",
                    f"Sensor temp ({self.current_sensor_temp}°C) is uncooled. Proceed anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
                if reply == QMessageBox.StandardButton.No:
                    return

            self.btn_run.setEnabled(False)
            self.btn_run.setText("ENGAGED...")
            self.update_collection_status("Locking hardware preview streams...", 2)
            
            self.worker.run_high_speed_stream(frames, interval, root_dir, trial_prefix, file_format, exposure_seconds, avg_factor)
            
        except ValueError:
            QMessageBox.critical(self, "Parameter Error", "Verify setup parameters.")

    def safe_shutdown_trigger(self):
        reply = QMessageBox.question(
            self, "Confirm Lab Shutdown",
            "Are you sure you want to turn off the cooler and take the hardware offline?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.lbl_status_msg.setText("<b>System Engine Status:</b> Shutting down TEC...")
            self.btn_run.setEnabled(False)
            self.btn_shutdown.setEnabled(False)
            self.close()

    def display_run_results(self, actual_duration, avg_speed_ms, total_frames, path):
        self.btn_run.setEnabled(True)
        self.btn_run.setText("⚡ TRIGGER HIGH-SPEED BURST")
        self.update_collection_status("Ready / Idle Feed Live", 0)
        
        calculated_fps = total_frames / actual_duration
        self.lbl_diag_fps.setText(f"Acquisition Velocity: <b>{round(calculated_fps, 2)} FPS</b>")
        self.lbl_diag_time.setText(f"True Profile Clock: <b>{round(actual_duration, 2)} s</b>")
        self.lbl_diag_readout.setText(f"Readout Delay: <b>{round(avg_speed_ms, 1)} ms/frame</b>")
        self.lbl_diag_path.setText(f"Output Folder Vector: <font color='#3aafa9'><b>{path}</b></font>")

    def closeEvent(self, event):
        self.ui_timer.stop()
        self.worker.stop_preview_loop()
        self.worker.close_hardware()
        self.hardware_thread.quit()
        self.hardware_thread.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())