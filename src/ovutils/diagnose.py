from __future__ import annotations

import importlib
import shutil
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiagnosticReport:
    python_version: str
    python_313: bool
    gil_enabled: bool
    amd_gpu_detected: bool
    rx7600_detected: bool
    vulkan_available: bool
    iree_runtime: bool
    iree_compiler: bool
    iree_import_onnx: bool
    iree_compile: bool
    openvino_available: bool
    openvino_devices: tuple[str, ...]


def _amd_gpu_detected() -> tuple[bool, bool]:
    amd = False
    rx7600 = False
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        vendor = card / "vendor"
        device = card / "device"
        try:
            vendor_id = vendor.read_text(encoding="ascii").strip().lower()
            device_id = device.read_text(encoding="ascii").strip().lower()
        except (OSError, UnicodeDecodeError):
            continue
        if vendor_id in {"0x1002", "1002"}:
            amd = True
            if device_id in {"0x7480", "7480"}:
                rx7600 = True

    lspci = shutil.which("lspci")
    if lspci:
        try:
            import subprocess

            output = subprocess.run(
                [lspci, "-nn"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            if "Advanced Micro Devices" in output or "AMD/ATI" in output:
                amd = True
            if "7480" in output or "RX 7600" in output:
                rx7600 = True
        except (OSError, subprocess.SubprocessError):
            pass
    return amd, rx7600


def collect_diagnostics() -> DiagnosticReport:
    gil_disabled = sysconfig.get_config_var("Py_GIL_DISABLED") == 1
    gil_enabled = not gil_disabled and getattr(sys, "_is_gil_enabled", lambda: True)()
    amd, rx7600 = _amd_gpu_detected()

    vulkan_available = shutil.which("vulkaninfo") is not None
    iree_runtime = False
    iree_compiler = False
    for module_name in ("iree.runtime", "iree.compiler"):
        try:
            importlib.import_module(module_name)
            if module_name == "iree.runtime":
                iree_runtime = True
            else:
                iree_compiler = True
        except ImportError:
            pass

    openvino_available = False
    openvino_devices: tuple[str, ...] = ()
    try:
        openvino = importlib.import_module("openvino")
        core = openvino.Core()
        openvino_available = True
        openvino_devices = tuple(str(name) for name in core.available_devices)
    except (ImportError, AttributeError, RuntimeError, TypeError):
        pass

    return DiagnosticReport(
        python_version=sys.version.split()[0],
        python_313=sys.version_info[:2] == (3, 13),
        gil_enabled=gil_enabled,
        amd_gpu_detected=amd,
        rx7600_detected=rx7600,
        vulkan_available=vulkan_available,
        iree_runtime=iree_runtime,
        iree_compiler=iree_compiler,
        iree_import_onnx=shutil.which("iree-import-onnx") is not None,
        iree_compile=shutil.which("iree-compile") is not None,
        openvino_available=openvino_available,
        openvino_devices=openvino_devices,
    )


def format_diagnostics(report: DiagnosticReport) -> list[str]:
    yes_no = lambda value: "yes" if value else "no"
    devices = ", ".join(report.openvino_devices) if report.openvino_devices else "none"
    lines = [
        "ovutils environment diagnostics",
        f"- Python: {report.python_version}",
        f"- Standard Python 3.13: {yes_no(report.python_313 and report.gil_enabled)}",
        f"- AMD GPU detected: {yes_no(report.amd_gpu_detected)}",
        f"- RX 7600 detected: {yes_no(report.rx7600_detected)}",
        f"- Vulkan runtime detected: {yes_no(report.vulkan_available)}",
        f"- OpenVINO runtime: {yes_no(report.openvino_available)}",
        f"- OpenVINO devices: {devices}",
        f"- IREE runtime: {yes_no(report.iree_runtime)}",
        f"- IREE compiler: {yes_no(report.iree_compiler)}",
        f"- iree-import-onnx: {yes_no(report.iree_import_onnx)}",
        f"- iree-compile: {yes_no(report.iree_compile)}",
    ]
    if (
        report.python_313
        and report.gil_enabled
        and report.iree_runtime
        and report.iree_import_onnx
        and report.iree_compile
    ):
        lines.append("- IREE smoke-test setup: ready")
    else:
        lines.append("- IREE smoke-test setup: incomplete")
    if report.rx7600_detected:
        lines.append("- Suggested IREE target: gfx1102")
    lines.append("- Suggested smoke models: DistilGPT-2 ONNX, Qwen3-0.6B ONNX")
    return lines
