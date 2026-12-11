"""Opt-in launch at Windows sign-in for the current account."""

import subprocess
import sys

if sys.platform == "win32":
    import winreg
else:
    winreg = None

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "LIMO"


def startup_command(executable):
    return subprocess.list2cmdline([str(executable), "--minimized"])


class WindowsStartup:
    def __init__(self, executable=None):
        self.executable = executable

    @property
    def available(self):
        return winreg is not None and self.executable is not None

    def enabled(self):
        if not self.available:
            return False
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                value, _ = winreg.QueryValueEx(key, VALUE_NAME)
                return value.casefold() == startup_command(self.executable).casefold()
        except FileNotFoundError:
            return False

    def set_enabled(self, enabled):
        if not self.available:
            raise OSError("Launch at sign-in is available in the Windows executable.")
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, VALUE_NAME, 0, winreg.REG_SZ, startup_command(self.executable))
            else:
                try:
                    winreg.DeleteValue(key, VALUE_NAME)
                except FileNotFoundError:
                    pass
