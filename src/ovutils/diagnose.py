from __future__ import annotations

import importlib
import importlib.metadata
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
    iree_vulkan_available: bool
    iree_runtime_version: str | None
    iree_compiler_version: str | None
    mesa_vulkan_version: str | None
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
    iree_vulkan_available = False
    iree_runtime_version = None
    iree_compiler_version = None
    mesa_vulkan_version = None
    try:
        iree_runtime_version = importlib.metadata.version("iree-base-runtime")
        iree_compiler_version = importlib.metadata.version("iree-base-compiler")
    except importlib.metadata.PackageNotFoundError:
        pass
    for module_name in ("iree.runtime", "iree.compiler"):
        try:
            importlib.import_module(module_name)
            if module_name == "iree.runtime":
                iree_runtime = True
            else:
                iree_compiler = True
        except ImportError:
            pass
    if iree_runtime:
        try:
            iree_runtime_module = importlib.import_module("iree.runtime")
            available_drivers = iree_runtime_module.query_available_drivers()
            iree_vulkan_available = "vulkan" in available_drivers
        except (AttributeError, ImportError, RuntimeError):
            pass

    vulkaninfo = shutil.which("vulkaninfo")
    if vulkaninfo:
        try:
            import subprocess

            output = subprocess.run(
                [vulkaninfo, "--summary"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            for line in output.splitlines():
                if "driverInfo" in line and "Mesa" in line:
                    mesa_vulkan_version = line.split("=", 1)[-1].strip()
                    break
        except (OSError, subprocess.SubprocessError):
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
        iree_vulkan_available=iree_vulkan_available,
        iree_runtime_version=iree_runtime_version,
        iree_compiler_version=iree_compiler_version,
        mesa_vulkan_version=mesa_vulkan_version,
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
        f"- IREE Vulkan HAL: {yes_no(report.iree_vulkan_available)}",
        f"- iree-import-onnx: {yes_no(report.iree_import_onnx)}",
        f"- iree-compile: {yes_no(report.iree_compile)}",
    ]
    if report.iree_runtime_version:
        lines.append(f"- IREE runtime version: {report.iree_runtime_version}")
    if report.iree_compiler_version:
        lines.append(f"- IREE compiler version: {report.iree_compiler_version}")
    if report.mesa_vulkan_version:
        lines.append(f"- Mesa Vulkan driver: {report.mesa_vulkan_version}")
    if (
        report.python_313
        and report.gil_enabled
        and report.iree_runtime
        and report.iree_vulkan_available
        and report.iree_import_onnx
        and report.iree_compile
    ):
        lines.append("- IREE smoke-test setup: ready")
    else:
        lines.append("- IREE smoke-test setup: incomplete")
    if report.rx7600_detected:
        lines.append("- Suggested IREE target: RDNA3 (verified; gfx1102-specific target was incompatible)")
        lines.append("- Estimated local memory budget: 8 GB VRAM; reserve ~4 GB for weights")
    lines.append("- Suggested smoke models: DistilGPT-2 ONNX, Qwen3-0.6B ONNX")
    return lines
