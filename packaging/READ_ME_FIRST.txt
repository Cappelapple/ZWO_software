ZWO Widefield Acquisition 0.2.0
================================

1. Install the ZWO camera driver on this PC first (from ZWO's website, "Software & Drivers",
   Windows camera driver). Without it, Windows cannot talk to the camera.
2. Plug the camera into a USB3 port directly on the PC (not a hub), and connect its 12 V
   power supply if it is a cooled model (the cooler needs it).
3. Run ZWO_Widefield.exe. Keep this whole folder together: the exe needs the _internal folder.
   - Choose the camera in the dropdown, then click Connect.
   - "Simulated camera" works without any hardware.
   - Start with  ZWO_Widefield.exe --sim  to preselect the simulator.
4. Set the data folder to a fast local drive (not OneDrive or a network drive).
5. Tools > Speed test measures the real frame rate for several image formats and says what
   is limiting it. Results appear in the Messages box.

Logs: %USERPROFILE%\.zwo_widefield\logs\zwo_widefield.log
Settings are remembered in %USERPROFILE%\.zwo_widefield\
