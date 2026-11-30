"""Entry point for PyInstaller / double-click launching. Use --sim to start with the simulator selected."""
import sys

from zwo_widefield.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
