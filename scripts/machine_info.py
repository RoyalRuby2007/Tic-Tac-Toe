"""Ghi cấu hình máy đo vào report/tables/machine.tex (Sprint 3).

Chạy trên máy đã chạy các thí nghiệm có đo thời gian:
    uv run python scripts/machine_info.py
"""
import os
import platform
import subprocess
import sys
from pathlib import Path

import numba
import numpy


def cpu_name():
    """Tên CPU: Windows lấy từ registry/wmic, Linux từ /proc/cpuinfo."""
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def ram_gb():
    """RAM tổng (GB), không cần thư viện ngoài."""
    if sys.platform == "win32":
        import ctypes

        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEM()
        m.dwLength = ctypes.sizeof(MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 2**30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def info():
    return {
        "CPU": cpu_name(),
        "Logical cores": str(os.cpu_count()),
        "RAM": f"{ram_gb():.0f} GB",
        "OS": f"{platform.system()} {platform.release()}",
        "Python": platform.python_version(),
        "NumPy / Numba": f"{numpy.__version__} / {numba.__version__}",
    }


def tex(d):
    esc = lambda s: s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
    rows = "\n".join(f"{k} & {esc(v)} \\\\" for k, v in d.items())
    return ("\\begin{table}[t]\n\\centering\n\\caption{Machine used for timed runs}\n"
            "\\label{tab:machine}\n\\begin{tabular}{@{}ll@{}}\n\\toprule\n"
            f"{rows}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


if __name__ == "__main__":
    d = info()
    for k, v in d.items():
        print(f"{k:14} {v}")
    out = Path(__file__).resolve().parents[1] / "report" / "tables" / "machine.tex"
    out.write_text(tex(d), encoding="utf-8")
    print("->", out)
