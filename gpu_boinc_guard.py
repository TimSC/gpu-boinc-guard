#!/usr/bin/env python3
"""
gpu_boinc_guard.py — Disable BOINC entirely (CPU + GPU) while non-BOINC
processes are making significant use of any GPU.

Logic (every CHECK_INTERVAL seconds):
  1. Sample per-GPU utilization and the list of compute processes per GPU
     via nvidia-smi.
  2. Classify each PID as BOINC (cgroup/exe path mentions boinc) or not.
  3. If ANY GPU has a non-BOINC compute process AND its utilization is at or
     above THRESHOLD percent, disable BOINC completely:
         boinccmd --set_run_mode never 0
         boinccmd --set_gpu_mode never 0
  4. Once utilization stays below THRESHOLD for REENABLE_AFTER checks
     (hysteresis), re-enable BOINC:
         boinccmd --set_run_mode auto 0
         boinccmd --set_gpu_mode auto 0

Note on attribution: nvidia-smi utilization is per-GPU, not per-process.
We treat a GPU as "non-BOINC loaded" only when it hosts at least one
non-BOINC compute process and its total utilization is above threshold.
If BOINC shares the same GPU, its utilization is counted too — this is a
deliberate conservative choice (better to pause BOINC than to starve
interactive work).

Configuration via environment variables:
  GPU_MONITOR_THRESHOLD          utilization percent (default 30)
  GPU_MONITOR_INTERVAL           seconds between checks (default 10)
  GPU_MONITOR_REENABLE_AFTER     consecutive quiet checks before re-enabling (default 6)
  GPU_MONITOR_DRY_RUN            "1" to log actions without calling boinccmd (default 0)
  GPU_MONITOR_IGNORE             comma-separated process names (comm or exe
                                 basename, case-insensitive) whose GPU use never
                                 triggers a suspend (default "steamwebhelper";
                                 set to "" to ignore nothing)
"""

import os
import pwd
import subprocess
import sys
import time

THRESHOLD = float(os.environ.get("GPU_MONITOR_THRESHOLD", "30"))
CHECK_INTERVAL = float(os.environ.get("GPU_MONITOR_INTERVAL", "10"))
REENABLE_AFTER = int(os.environ.get("GPU_MONITOR_REENABLE_AFTER", "6"))
DRY_RUN = os.environ.get("GPU_MONITOR_DRY_RUN", "0") == "1"
IGNORE = {
    n.strip().lower()
    for n in os.environ.get("GPU_MONITOR_IGNORE", "steamwebhelper").split(",")
    if n.strip()
}


def log(msg: str) -> None:
    print(f"[gpu-boinc-guard] {msg}", flush=True)


def run(cmd: list[str]) -> str:
    return subprocess.run(
        cmd, capture_output=True, text=True, check=True, timeout=30
    ).stdout


def get_gpus() -> list[dict]:
    """Return [{index, uuid, util}] for each NVIDIA GPU."""
    out = run([
        "nvidia-smi",
        "--query-gpu=index,uuid,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for line in out.strip().splitlines():
        idx, uuid, util = (p.strip() for p in line.split(",", 2))
        gpus.append({"index": int(idx), "uuid": uuid, "util": float(util)})
    return gpus


def get_compute_apps() -> dict[str, list[int]]:
    """Map GPU uuid -> PIDs of processes with a CUDA context on it."""
    out = run([
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader",
    ])
    apps: dict[str, list[int]] = {}
    for line in out.strip().splitlines():
        if not line.strip():
            return apps
        uuid, pid = (p.strip() for p in line.split(",", 1))
        apps.setdefault(uuid, []).append(int(pid))
    return apps


def is_boinc(pid: int) -> bool:
    """Classify a PID as BOINC if its cgroup, exe or cmdline mentions boinc."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            if "boinc" in f.read():
                return True
    except OSError:
        pass
    try:
        exe = os.readlink(f"/proc/{pid}/exe")
        if "boinc" in exe.lower():
            return True
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            if b"boinc" in f.read().lower():
                return True
    except OSError:
        pass
    return False


def get_pmon() -> dict[tuple[int, int], dict]:
    """One sample of per-process GPU stats: (gpu_index, pid) -> stats.

    Includes graphics (G) as well as compute (C) processes, since both
    contribute to the per-GPU utilization figure.
    """
    try:
        out = run(["nvidia-smi", "pmon", "-c", "1", "-s", "um"])
    except Exception as e:
        log(f"  (nvidia-smi pmon failed: {e!r})")
        return {}
    stats: dict[tuple[int, int], dict] = {}
    for line in out.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(None, 11)
        if len(parts) < 4 or parts[1] == "-":
            continue
        try:
            key = (int(parts[0]), int(parts[1]))
        except ValueError:
            continue
        stats[key] = {
            "type": parts[2],
            "sm": parts[3],
            "mem": parts[4] if len(parts) > 4 else "-",
            "fb": parts[9] if len(parts) > 9 else "-",
        }
    return stats


def proc_info(pid: int) -> dict:
    """Best-effort details about a PID from /proc."""
    info = {"comm": "?", "user": "?", "ppid": "?", "cmdline": "?", "cgroup": "?"}
    try:
        with open(f"/proc/{pid}/comm") as f:
            info["comm"] = f.read().strip()
    except OSError:
        info["comm"] = "<exited>"
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
            info["cmdline"] = (cmd[:300] + "...") if len(cmd) > 300 else cmd
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Uid:"):
                    uid = int(line.split()[1])
                    try:
                        info["user"] = pwd.getpwuid(uid).pw_name
                    except KeyError:
                        info["user"] = str(uid)
                elif line.startswith("PPid:"):
                    info["ppid"] = line.split()[1]
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            info["cgroup"] = f.read().strip().splitlines()[-1].split(":", 2)[-1]
    except (OSError, IndexError):
        pass
    return info


def log_trigger_details(gpu: dict, compute_pids: list[int]) -> None:
    """Log every process on the triggering GPU with per-process usage."""
    pmon = get_pmon()
    pids = set(compute_pids) | {pid for (idx, pid) in pmon if idx == gpu["index"]}
    log(
        f"  suspend trigger detail for GPU {gpu['index']} ({gpu['uuid']}), "
        f"total util {gpu['util']:.0f}%, {len(pids)} process(es):"
    )
    for pid in sorted(pids):
        st = pmon.get((gpu["index"], pid), {})
        info = proc_info(pid)
        cls = (
            "BOINC" if is_boinc(pid)
            else "IGNORED" if is_ignored(pid)
            else "NON-BOINC"
        )
        kind = st.get("type", "C" if pid in compute_pids else "?")
        log(
            f"    pid={pid} [{cls}] type={kind} sm={st.get('sm', '?')}% "
            f"mem={st.get('mem', '?')}% fb={st.get('fb', '?')}MB "
            f"user={info['user']} ppid={info['ppid']} comm={info['comm']} "
            f"counts_for_trigger={'yes' if pid in compute_pids and cls == 'NON-BOINC' else 'no'}"
        )
        log(f"      cmdline: {info['cmdline']}")
        log(f"      cgroup:  {info['cgroup']}")


def is_ignored(pid: int) -> bool:
    """True if the PID's comm or exe basename is in the GPU_MONITOR_IGNORE list."""
    if not IGNORE:
        return False
    names = set()
    try:
        with open(f"/proc/{pid}/comm") as f:
            names.add(f.read().strip().lower())
    except OSError:
        pass
    try:
        names.add(os.path.basename(os.readlink(f"/proc/{pid}/exe")).lower())
    except OSError:
        pass
    return bool(names & IGNORE)


def counts_for_trigger(pid: int) -> bool:
    """A process counts toward a suspend unless it is BOINC or ignored."""
    return not is_boinc(pid) and not is_ignored(pid)


def boinc(action: str, mode: str) -> None:
    cmd = ["boinccmd", f"--set_{action}_mode", mode, "0"]
    if DRY_RUN:
        log(f"DRY RUN: {' '.join(cmd)}")
        return
    try:
        run(cmd)
        log(f"Executed: {' '.join(cmd)}")
    except subprocess.CalledProcessError as e:
        log(f"FAILED: {' '.join(cmd)} -> {e.stderr.strip() or e}")


def main() -> int:
    log(
        f"starting: threshold={THRESHOLD}% interval={CHECK_INTERVAL}s "
        f"reenable_after={REENABLE_AFTER} checks dry_run={DRY_RUN} "
        f"ignore={','.join(sorted(IGNORE)) or '(none)'}"
    )
    # BOINC's actual mode at startup is unknown (it may have been left
    # disabled by a previous run), so start as None: the first decision,
    # disable or enable, is always sent.
    disabled: bool | None = None
    quiet_checks = 0
    log(
        "initial BOINC state unknown: will disable immediately if triggered, "
        f"otherwise enable after {REENABLE_AFTER} quiet checks "
        f"(~{REENABLE_AFTER * CHECK_INTERVAL:.0f}s)"
    )

    while True:
        try:
            gpus = get_gpus()
            apps = get_compute_apps()

            for gpu in gpus:
                pids = apps.get(gpu["uuid"], [])
                non_boinc = [p for p in pids if counts_for_trigger(p)]
                if not non_boinc:
                    continue
                if gpu["util"] >= THRESHOLD:
                    names = []
                    for p in non_boinc:
                        try:
                            with open(f"/proc/{p}/comm") as f:
                                names.append(f.read().strip())
                        except OSError:
                            names.append(f"pid={p}")
                    log(
                        f"GPU {gpu['index']}: util {gpu['util']:.0f}% >= "
                        f"{THRESHOLD:.0f}% with non-BOINC, non-ignored process(es): "
                        f"{', '.join(names)}"
                    )
                    if not disabled:
                        log_trigger_details(gpu, pids)
                        boinc("run", "never")   # disable CPU work
                        boinc("gpu", "never")   # disable GPU work
                        disabled = True
                        quiet_checks = 0
                    else:
                        quiet_checks = 0
                else:
                    log(
                        f"GPU {gpu['index']}: util {gpu['util']:.0f}% below "
                        f"threshold (non-BOINC, non-ignored process(es) present)"
                    )

            # Re-enable only after REENABLE_AFTER consecutive quiet checks
            # across ALL GPUs.
            if disabled is not False:  # disabled, or unknown at startup
                all_quiet = all(
                    g["util"] < THRESHOLD
                    or not any(counts_for_trigger(p) for p in apps.get(g["uuid"], []))
                    for g in gpus
                )
                if all_quiet:
                    quiet_checks += 1
                else:
                    quiet_checks = 0
                if quiet_checks >= REENABLE_AFTER:
                    boinc("run", "auto")
                    boinc("gpu", "auto")
                    disabled = False
                    quiet_checks = 0

        except subprocess.CalledProcessError as e:
            log(f"nvidia-smi failed: {e.stderr.strip() or e}")
        except Exception as e:  # never let the guard die on a transient error
            log(f"error: {e!r}")

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)