"""ENGINE-1943 (v0.4.2): Clean-room Linux /sys/class/kfd AMD GPU architecture auto-detector
for `njae check` on Linux.

Reads /sys/class/kfd/kfd/topology/nodes/*/properties without spawning subprocesses:
- Keys GPU nodes on gfx_target_version != 0 (NOT cpu_cores_count, so APUs work).
- Decodes gfx_target_version = major*10000 + minor*100 + stepping with minor & stepping in hex
  (e.g. 90006 -> gfx906, 90010 -> gfx90a, 90012 -> gfx90c, 90402 -> gfx942, 120001 -> gfx1201).
- Maps targets to ROCm bundle families; never sets HSA_OVERRIDE_GFX_VERSION itself.
"""
import os
import shutil

DEFAULT_KFD_ROOT = "/sys/class/kfd/kfd/topology/nodes"
DEFAULT_KFD_DEV = "/dev/kfd"


def decode_gfx_target(version):
    """Decode Linux kfd_topology gfx_target_version integer into 'gfx...' string (None if <= 0)."""
    try:
        v = int(version)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    major = v // 10000
    minor = (v % 10000) // 100
    stepping = v % 100
    return f"gfx{major}{minor:x}{stepping:x}"


def target_family(target):
    """Map a decoded gfx target to (family_name, stream, label).
    stream is 'stable', 'nightly', or None when no bundle exists."""
    if not target or not target.startswith("gfx"):
        return (None, None, "unsupported")
    if target == "gfx906":
        return ("gfx906", "nightly", "unverified runtime")
    if target == "gfx908":
        return ("gfx908", "stable", "built, not measured on the card")
    if target == "gfx90a":
        return ("gfx90a", "stable", "built, not measured on the card")
    if target.startswith("gfx103") and len(target) == 7:
        return ("gfx103X", "stable", "built, not measured on the card")
    if target.startswith("gfx110") and len(target) == 7:
        return ("gfx110X", "stable", "built, not measured on the card")
    if target.startswith("gfx115") and len(target) == 7:
        return ("gfx115X", "stable", "built, not measured on the card")
    if target.startswith("gfx120") and len(target) == 7:
        return ("gfx120X", "stable", "built, not measured on the card")
    return (None, None, "unsupported")


def _parse_properties(text):
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = int(parts[1], 0)
            except ValueError:
                out[parts[0]] = parts[1]
    return out


def read_kfd_gpus(kfd_root=DEFAULT_KFD_ROOT):
    """Enumerate AMD GPU nodes from KFD topology in numeric node order.
    Returns a list of dicts with node_id, hip_index, target, family, stream, label,
    simd_count, wave_front_size, is_apu."""
    if not kfd_root or not os.path.isdir(kfd_root):
        return []
    entries = []
    try:
        names = os.listdir(kfd_root)
    except OSError:
        return []
    for name in names:
        if not name.isdigit():
            continue
        entries.append((int(name), os.path.join(kfd_root, name, "properties")))
    entries.sort(key=lambda x: x[0])

    gpus = []
    for node_id, prop_path in entries:
        try:
            with open(prop_path, "r", encoding="utf-8", errors="replace") as f:
                props = _parse_properties(f.read())
        except OSError:
            continue
        gfx_ver = props.get("gfx_target_version", 0)
        if not isinstance(gfx_ver, int) or gfx_ver <= 0:
            continue
        simd = props.get("simd_count", 0)
        if not isinstance(simd, int) or simd <= 0:
            continue
        target = decode_gfx_target(gfx_ver)
        if not target:
            continue
        family, stream, label = target_family(target)
        wave = props.get("wave_front_size", 0)
        cpu_cores = props.get("cpu_cores_count", 0)
        gpus.append({
            "node_id": node_id,
            "hip_index": len(gpus),
            "gfx_target_version": gfx_ver,
            "target": target,
            "family": family,
            "stream": stream,
            "label": label,
            "simd_count": simd,
            "wave_front_size": wave if isinstance(wave, int) else 0,
            "is_apu": isinstance(cpu_cores, int) and cpu_cores > 0,
        })
    return gpus


def check_kfd_access(dev_path=DEFAULT_KFD_DEV, access_fn=os.access, exists_fn=os.path.exists):
    """Return (ok, reason) for /dev/kfd readability/writability."""
    if not exists_fn(dev_path):
        return (False, "no /dev/kfd device; Vulkan is used")
    if not access_fn(dev_path, os.R_OK | os.W_OK):
        return (False, "no read/write access to /dev/kfd (add yourself to the render/video group); Vulkan is used")
    return (True, None)


def gpu_l2_cache_mib(target):
    """Estimate on-die L2 / Infinity Cache size in MiB for an AMD gfx target (0 if unknown)."""
    if not target:
        return 0
    t = str(target).lower()
    if t == "gfx1100":
        return 96
    if t in ("gfx1201", "gfx1101"):
        return 64
    if t == "gfx1030":
        return 128
    if t == "gfx1031":
        return 96
    if t in ("gfx906", "gfx908", "gfx90a"):
        return 4
    return 0


def amd_runtime_plan(kfd_root=DEFAULT_KFD_ROOT, dev_path=DEFAULT_KFD_DEV, env=None,
                     access_fn=os.access, exists_fn=os.path.exists, which_fn=shutil.which):
    """Summarize Linux AMD KFD detection and fallbacks without mutating env vars."""
    env = os.environ if env is None else env
    notes = []
    if env.get("HSA_OVERRIDE_GFX_VERSION"):
        notes.append(f"HSA_OVERRIDE_GFX_VERSION={env['HSA_OVERRIDE_GFX_VERSION']} is set by the user (njae never sets it)")      # critic F6: the check line adds its own prefix
    gpus = read_kfd_gpus(kfd_root=kfd_root)
    kfd_ok, kfd_reason = check_kfd_access(dev_path=dev_path, access_fn=access_fn, exists_fn=exists_fn)
    if not gpus:
        return {"gpus": [], "kfd_ok": kfd_ok, "fallback_reason": "no KFD GPU nodes found; Vulkan is used", "notes": notes}
    if not kfd_ok:
        return {"gpus": gpus, "kfd_ok": False, "fallback_reason": kfd_reason, "notes": notes}
    return {"gpus": gpus, "kfd_ok": True, "fallback_reason": None, "notes": notes}
