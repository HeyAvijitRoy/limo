"""Files that ship with LIMO: the logo, icons and license texts.

In a PyInstaller build they are unpacked to ``sys._MEIPASS``; when running from source they are
read from the repository root.
"""

import os
import sys

_SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_resource_path(*parts):
    return os.path.join(getattr(sys, "_MEIPASS", _SOURCE_ROOT), *parts)
