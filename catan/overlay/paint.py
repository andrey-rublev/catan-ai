"""Smooth shapes and text on a see-through picture, drawn with GDI+."""
from __future__ import annotations

import ctypes
from ctypes import POINTER, byref, c_float, c_int, c_uint32, c_void_p, c_wchar_p
from functools import lru_cache

import numpy as np

PARGB = 0xE200B  # Blue, green, red, alpha, with the colors already multiplied by alpha.
Color = tuple[int, int, int] | tuple[int, int, int, int]


class _Start(ctypes.Structure):
    _fields_ = [("version", c_uint32), ("callback", c_void_p), ("no_thread", c_int), ("no_codecs", c_int)]


class _Rect(ctypes.Structure):
    _fields_ = [("x", c_float), ("y", c_float), ("w", c_float), ("h", c_float)]


@lru_cache(None)
def _gdi():
    lib, token = ctypes.WinDLL("gdiplus"), c_void_p()
    if lib.GdiplusStartup(byref(token), byref(_Start(1, None, 0, 0)), None):
        raise OSError("GDI+ did not start")
    return lib


def _call(name: str, *args) -> None:
    if status := getattr(_gdi(), name)(*args):
        raise OSError(f"{name} failed with status {status}")


def _argb(color: Color) -> c_uint32:
    r, g, b, a = (*color, 255)[:4]
    return c_uint32(a << 24 | r << 16 | g << 8 | b)


@lru_cache(None)
def _font(size: float, bold: bool) -> c_void_p:
    family, font = c_void_p(), c_void_p()
    for name in ("Segoe UI Semibold" if bold else "Segoe UI", "Segoe UI", "Arial"):
        if not _gdi().GdipCreateFontFamilyFromName(c_wchar_p(name), None, byref(family)):
            break
    _call("GdipCreateFont", family, c_float(size), c_int(0), c_int(2), byref(font))  # Regular, in pixels.
    return font


@lru_cache(None)
def _format() -> c_void_p:
    out = c_void_p()
    _call("GdipStringFormatGetGenericTypographic", byref(out))
    return out


class Canvas:
    """A picture of its own. ``pixels`` is height x width x (blue, green, red, alpha)."""

    def __init__(self, width: int, height: int):
        self.width, self.height = int(width), int(height)
        self.pixels = np.zeros((self.height, self.width, 4), np.uint8)
        self._bitmap, self._pen = c_void_p(), c_void_p()
        _call("GdipCreateBitmapFromScan0", c_int(self.width), c_int(self.height), c_int(4 * self.width), c_int(PARGB),
              c_void_p(self.pixels.ctypes.data), byref(self._bitmap))
        _call("GdipGetImageGraphicsContext", self._bitmap, byref(self._pen))
        _call("GdipSetSmoothingMode", self._pen, c_int(4))
        _call("GdipSetPixelOffsetMode", self._pen, c_int(4))
        _call("GdipSetTextRenderingHint", self._pen, c_int(3))

    def __del__(self):
        if self._pen:
            _gdi().GdipDeleteGraphics(self._pen)
        if self._bitmap:
            _gdi().GdipDisposeImage(self._bitmap)

    def done(self) -> np.ndarray:
        _call("GdipFlush", self._pen, c_int(1))
        return self.pixels

    def _shape(self, path: c_void_p, fill: Color | None, line: Color | None, width: float) -> None:
        if fill:
            brush = c_void_p()
            _call("GdipCreateSolidFill", _argb(fill), byref(brush))
            _call("GdipFillPath", self._pen, brush, path)
            _gdi().GdipDeleteBrush(brush)
        if line:
            pen = c_void_p()
            _call("GdipCreatePen1", _argb(line), c_float(width), c_int(2), byref(pen))
            _call("GdipSetPenLineJoin", pen, c_int(2))
            _call("GdipDrawPath", self._pen, pen, path)
            _gdi().GdipDeletePen(pen)
        _gdi().GdipDeletePath(path)

    def box(self, x: float, y: float, w: float, h: float, radius: float = 0, fill: Color | None = None, line: Color | None = None,
            width: float = 1) -> None:
        path, d = c_void_p(), max(.1, min(2 * radius, w, h))
        _call("GdipCreatePath", c_int(0), byref(path))
        for a, b, start in ((x, y, 180), (x + w - d, y, 270), (x + w - d, y + h - d, 0), (x, y + h - d, 90)):
            _call("GdipAddPathArc", path, c_float(a), c_float(b), c_float(d), c_float(d), c_float(start), c_float(90))
        _call("GdipClosePathFigure", path)
        self._shape(path, fill, line, width)

    def dot(self, x: float, y: float, r: float, fill: Color | None = None, line: Color | None = None, width: float = 1) -> None:
        self.box(x - r, y - r, 2 * r, 2 * r, r, fill, line, width)

    def polygon(self, points: list[tuple[float, float]], fill: Color | None = None, line: Color | None = None, width: float = 1) -> None:
        path, flat = c_void_p(), (c_float * (2 * len(points)))(*(v for p in points for v in p))
        _call("GdipCreatePath", c_int(0), byref(path))
        _call("GdipAddPathPolygon", path, flat, c_int(len(points)))
        self._shape(path, fill, line, width)

    def measure(self, text: str, size: float, bold: bool = False, width: float = 10_000) -> tuple[float, float]:
        out = _Rect()
        _call("GdipMeasureString", self._pen, c_wchar_p(text), c_int(-1), _font(size, bold), byref(_Rect(0, 0, width, 10_000)), _format(),
              byref(out), None, None)
        return out.w, out.h

    def text(self, x: float, y: float, text: str, size: float, color: Color, bold: bool = False, width: float = 10_000) -> float:
        """Write, with line breaks to fit the width. Returns the height."""
        brush = c_void_p()
        _call("GdipCreateSolidFill", _argb(color), byref(brush))
        _call("GdipDrawString", self._pen, c_wchar_p(text), c_int(-1), _font(size, bold), byref(_Rect(x, y, width, 10_000)), _format(), brush)
        _gdi().GdipDeleteBrush(brush)
        return self.measure(text, size, bold, width)[1]


def over(pixels: np.ndarray, image: np.ndarray, x: int, y: int) -> None:
    """Lay a finished picture on an RGB image, as Windows does on the screen. For tests and previews."""
    h, w = min(pixels.shape[0], image.shape[0] - y), min(pixels.shape[1], image.shape[1] - x)
    part, top = image[y:y + h, x:x + w], pixels[:h, :w].astype(np.uint16)
    part[:] = np.minimum(255, top[..., 2::-1] + part * (255 - top[..., 3:]) // 255)
