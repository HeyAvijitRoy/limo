from types import SimpleNamespace

from limo_project.engine import windows_startup


class RegistryKey:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_windows_launch_at_signin_is_opt_in_and_reversible(monkeypatch):
    values = {}

    def query(_, name):
        if name not in values:
            raise FileNotFoundError(name)
        return values[name], 1

    def delete(_, name):
        if name not in values:
            raise FileNotFoundError(name)
        del values[name]

    registry = SimpleNamespace(
        HKEY_CURRENT_USER=0, KEY_SET_VALUE=2, REG_SZ=1,
        OpenKey=lambda *_: RegistryKey(), CreateKeyEx=lambda *_: RegistryKey(),
        QueryValueEx=query, DeleteValue=delete,
        SetValueEx=lambda _, name, reserved, value_type, value: values.update({name: value}),
    )
    monkeypatch.setattr(windows_startup, "winreg", registry)
    startup = windows_startup.WindowsStartup(r"C:\Program Files\LIMO\LIMO.exe")
    assert startup.available and not startup.enabled()
    startup.set_enabled(True)
    assert values["LIMO"] == r'"C:\Program Files\LIMO\LIMO.exe" --minimized'
    assert startup.enabled()
    startup.set_enabled(False)
    startup.set_enabled(False)
    assert not startup.enabled()
