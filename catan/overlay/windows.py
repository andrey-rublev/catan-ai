"""Pictures above other programs, and a look at the screen. Windows only.

Our own windows are left out of screen captures. Otherwise the coach would read its own marks instead of the game.
"""
from __future__ import annotations

import ctypes
from ctypes import POINTER, byref, c_int, c_long, c_size_t, c_ssize_t, c_ubyte, c_uint, c_void_p, wintypes as w
from typing import Callable

import numpy as np

user, gdi = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("gdi32", use_last_error=True)
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
PROC = ctypes.WINFUNCTYPE(c_ssize_t, w.HWND, c_uint, c_size_t, c_ssize_t)


class _Class(ctypes.Structure):
    _fields_ = [("style", c_uint), ("proc", PROC), ("extra", c_int), ("extra2", c_int), ("instance", w.HINSTANCE), ("icon", w.HICON),
                ("cursor", w.HANDLE), ("brush", w.HBRUSH), ("menu", w.LPCWSTR), ("name", w.LPCWSTR)]


class _Header(ctypes.Structure):
    _fields_ = [("size", w.DWORD), ("width", c_long), ("height", c_long), ("planes", w.WORD), ("bits", w.WORD), ("compression", w.DWORD),
                ("image", w.DWORD), ("x", c_long), ("y", c_long), ("used", w.DWORD), ("important", w.DWORD)]


class _Blend(ctypes.Structure):
    _fields_ = [("op", c_ubyte), ("flags", c_ubyte), ("alpha", c_ubyte), ("format", c_ubyte)]


class _Monitor(ctypes.Structure):
    _fields_ = [("size", w.DWORD), ("area", w.RECT), ("work", w.RECT), ("flags", w.DWORD)]


def _declare(lib, name: str, result, *args) -> None:
    function = getattr(lib, name)
    function.restype, function.argtypes = result, args


for _row in (
        (user, "DefWindowProcW", c_ssize_t, w.HWND, c_uint, c_size_t, c_ssize_t), (user, "RegisterClassW", w.ATOM, POINTER(_Class)),
        (user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, c_int, c_int, c_int, c_int, w.HWND, w.HMENU, w.HINSTANCE, c_void_p),
        (user, "DestroyWindow", w.BOOL, w.HWND), (user, "ShowWindow", w.BOOL, w.HWND, c_int),
        (user, "SetWindowPos", w.BOOL, w.HWND, w.HWND, c_int, c_int, c_int, c_int, c_uint),
        (user, "SetWindowDisplayAffinity", w.BOOL, w.HWND, w.DWORD), (user, "GetWindowRect", w.BOOL, w.HWND, POINTER(w.RECT)),
        (user, "UpdateLayeredWindow", w.BOOL, w.HWND, w.HDC, POINTER(w.POINT), POINTER(w.SIZE), w.HDC, POINTER(w.POINT), w.DWORD, POINTER(_Blend), w.DWORD),
        (user, "PeekMessageW", w.BOOL, POINTER(w.MSG), w.HWND, c_uint, c_uint, c_uint), (user, "TranslateMessage", w.BOOL, POINTER(w.MSG)),
        (user, "DispatchMessageW", c_ssize_t, POINTER(w.MSG)), (user, "LoadCursorW", w.HANDLE, w.HINSTANCE, c_void_p),
        (user, "GetDC", w.HDC, w.HWND), (user, "ReleaseDC", c_int, w.HWND, w.HDC), (user, "MonitorFromPoint", w.HANDLE, w.POINT, w.DWORD),
        (user, "GetMonitorInfoW", w.BOOL, w.HANDLE, POINTER(_Monitor)), (user, "GetCursorPos", w.BOOL, POINTER(w.POINT)),
        (gdi, "CreateCompatibleDC", w.HDC, w.HDC), (gdi, "DeleteDC", w.BOOL, w.HDC), (gdi, "DeleteObject", w.BOOL, w.HGDIOBJ),
        (gdi, "SelectObject", w.HGDIOBJ, w.HDC, w.HGDIOBJ), (gdi, "GdiFlush", w.BOOL),
        (gdi, "CreateDIBSection", w.HBITMAP, w.HDC, POINTER(_Header), c_uint, POINTER(c_void_p), w.HANDLE, w.DWORD),
        (gdi, "BitBlt", w.BOOL, w.HDC, c_int, c_int, c_int, c_int, w.HDC, c_int, c_int, w.DWORD), (kernel, "GetModuleHandleW", w.HMODULE, w.LPCWSTR)):
    _declare(*_row)


def sharp() -> None:
    """Real pixels in this thread, whatever size Windows gives to text and apps."""
    try:
        _declare(user, "SetThreadDpiAwarenessContext", c_void_p, c_void_p)
        user.SetThreadDpiAwarenessContext(c_void_p(-4))
    except AttributeError:
        raise OSError("The coach over the game needs Windows 10 or 11.")


def monitor() -> tuple[int, int, int, int]:
    """Left, top, width and height of the screen with the mouse."""
    spot, about = w.POINT(), _Monitor(size=ctypes.sizeof(_Monitor))
    user.GetCursorPos(byref(spot))
    if not user.GetMonitorInfoW(user.MonitorFromPoint(spot, 2), byref(about)):
        raise OSError("Windows does not say how large the screen is.")
    a = about.area
    return a.left, a.top, a.right - a.left, a.bottom - a.top


def size() -> float:
    """How large to draw: 1 on a plain 1920 x 1080 screen, more where Windows shows everything larger."""
    height = monitor()[3]
    return min(2.5, max(.9, height / 1080, .85 * user.GetDpiForSystem() / 96))


class _Sheet:
    """Memory that Windows and NumPy both see: height x width x (blue, green, red, alpha)."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.dc = gdi.CreateCompatibleDC(None)
        about, bits = _Header(ctypes.sizeof(_Header), width, -height, 1, 32), c_void_p()
        self.bitmap = gdi.CreateDIBSection(self.dc, byref(about), 0, byref(bits), None, 0)
        if not self.bitmap:
            gdi.DeleteDC(self.dc)
            raise OSError("Windows gave no memory for a picture.")
        self.old = gdi.SelectObject(self.dc, self.bitmap)
        self.pixels = np.ctypeslib.as_array(ctypes.cast(bits, POINTER(c_ubyte)), (height, width, 4))

    def close(self) -> None:
        if self.dc:
            gdi.SelectObject(self.dc, self.old), gdi.DeleteObject(self.bitmap), gdi.DeleteDC(self.dc)
            self.dc = None


class Eye:
    """Looks at one screen. A picture lives in memory until the next one replaces it."""

    def __init__(self, area: tuple[int, int, int, int]):
        self.area = area
        self.sheet = _Sheet(area[2], area[3])

    def look(self) -> np.ndarray | None:
        """The screen now, or None while Windows shows none, such as when it is locked."""
        x, y, width, height = self.area
        source = user.GetDC(None)
        try:
            good = gdi.BitBlt(self.sheet.dc, 0, 0, width, height, source, x, y, 0x00CC0020)
        finally:
            user.ReleaseDC(None, source)
        gdi.GdiFlush()
        return self.sheet.pixels if good else None

    def close(self) -> None:
        self.sheet.close()


class Layer:
    """A picture above all programs. Without ``press`` the mouse goes through it.

    ``press(x, y)`` gets clicks. The top ``grip`` pixels move the window, and ``moved(x, y)`` then hears where to.
    Use it only from the thread that made it.
    """

    _made: dict[int, "Layer"] = {}
    _class: PROC | None = None

    def __init__(self, title: str, press: Callable | None = None, moved: Callable | None = None, captured: bool = False):
        self.press, self.moved, self.grip, self.keep = press, moved, 0, 0
        self.shown = False
        module = kernel.GetModuleHandleW(None)
        if Layer._class is None:
            Layer._class = PROC(Layer._hear)
            kind = _Class(proc=Layer._class, instance=module, name="CatanAICoach", cursor=user.LoadCursorW(None, c_void_p(32512)))
            if not user.RegisterClassW(byref(kind)):
                raise ctypes.WinError(ctypes.get_last_error())
        # Layered, always on top, no task bar button and never the active window. The mouse passes unless clicks are wanted.
        style = 0x80000 | 0x8 | 0x80 | 0x8000000 | (0 if press else 0x20)
        self.window = user.CreateWindowExW(style, "CatanAICoach", title, 0x80000000, 0, 0, 1, 1, None, None, module, None)
        if not self.window:
            raise ctypes.WinError(ctypes.get_last_error())
        Layer._made[self.window] = self
        if not captured and not user.SetWindowDisplayAffinity(self.window, 0x11):
            self.close()
            raise OSError("The coach over the game needs Windows 10 version 2004 or newer.")

    @staticmethod
    def _hear(window, message, a, b):
        self = Layer._made.get(window)
        if self and self.press:
            x, y = ctypes.c_short(b & 0xFFFF).value, ctypes.c_short(b >> 16 & 0xFFFF).value
            if message == 0x21:  # WM_MOUSEACTIVATE: the game stays the active window.
                return 3
            if message == 0x84:  # WM_NCHITTEST
                area = w.RECT()
                user.GetWindowRect(window, byref(area))
                return 2 if y - area.top < self.grip and x < area.right - self.keep else 1
            if message == 0x202:  # WM_LBUTTONUP
                self.press(x, y)
                return 0
            if message == 0x232 and self.moved:  # WM_EXITSIZEMOVE
                area = w.RECT()
                user.GetWindowRect(window, byref(area))
                self.moved(area.left, area.top)
                return 0
        return user.DefWindowProcW(window, message, a, b)

    def show(self, pixels: np.ndarray, x: int, y: int) -> None:
        height, width = pixels.shape[:2]
        sheet = _Sheet(width, height)
        try:
            sheet.pixels[:] = pixels
            blend = _Blend(0, 0, 255, 1)
            if not user.UpdateLayeredWindow(self.window, None, byref(w.POINT(x, y)), byref(w.SIZE(width, height)), sheet.dc, byref(w.POINT(0, 0)), 0,
                                            byref(blend), 2):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            sheet.close()
        # Above other windows that stay on top, without becoming the active one.
        user.SetWindowPos(self.window, w.HWND(-1), 0, 0, 0, 0, 0x1 | 0x2 | 0x10 | 0x40)
        self.shown = True

    def hide(self) -> None:
        if self.shown:
            user.ShowWindow(self.window, 0)
            self.shown = False

    def close(self) -> None:
        if self.window:
            Layer._made.pop(self.window, None)
            user.DestroyWindow(self.window)
            self.window = None


def pump() -> None:
    """Hand waiting messages to this thread's windows."""
    message = w.MSG()
    while user.PeekMessageW(byref(message), None, 0, 0, 1):
        user.TranslateMessage(byref(message))
        user.DispatchMessageW(byref(message))
