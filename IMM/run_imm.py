import sys
import os

if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(__file__)

sys.path.insert(0, BASE_DIR)

from gui.gui_app import App

if __name__ == "__main__":
    app = App()
    app.mainloop()