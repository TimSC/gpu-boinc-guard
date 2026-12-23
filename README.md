# gpu-boinc-guard

Disables BOINC **entirely** (CPU and GPU work) whenever a non-BOINC process
is using any GPU above a utilization threshold, and re-enables it once the
GPUs stay quiet for a while.

## Files

- `gpu_boinc_guard.py` — the monitor loop
- `gpu-boinc-guard.service` — systemd unit

## How it works

Every 10 seconds:

1. `nvidia-smi` reports per-GPU utilization and the PIDs of processes with
   CUDA contexts, per GPU.
2. Each PID is classified BOINC vs non-BOINC via `/proc/<pid>/cgroup`,
   `/proc/<pid>/exe` and `/proc/<pid>/cmdline`.
   Processes named in `GPU_MONITOR_IGNORE` are skipped like BOINC ones.
   When a suspend fires, every process on that GPU is logged with its
   own SM%, memory, user, command line and cgroup.
3. If **any** GPU has a non-BOINC process **and** utilization ≥ threshold
   (default 30%), the guard runs:
   ```
   boinccmd --set_run_mode never 0   # CPU work off
   boinccmd --set_gpu_mode never 0   # GPU work off
   ```
4. After 6 consecutive quiet checks (~60 s) across all GPUs, it restores:
   ```
   boinccmd --set_run_mode auto 0
   boinccmd --set_gpu_mode auto 0
   ```

Caveat: GPU utilization is a per-GPU measurement, not per-process. If BOINC
shares a GPU with other workloads, its utilization is counted too — a
deliberate conservative choice.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GPU_MONITOR_THRESHOLD` | `30` | Utilization percent to trigger disable |
| `GPU_MONITOR_INTERVAL` | `10` | Seconds between checks |
| `GPU_MONITOR_REENABLE_AFTER` | `6` | Consecutive quiet checks before re-enabling |
| `GPU_MONITOR_DRY_RUN` | `0` | `1` = log actions without calling boinccmd |
| `GPU_MONITOR_IGNORE` | `steamwebhelper` | Comma-separated process names (comm or exe basename, case-insensitive) treated like BOINC: they never trigger a suspend. Setting it replaces the default, so include `steamwebhelper` if you still want it ignored |

## Install

The service needs root (to read `gui_rpc_auth.cfg` for `boinccmd` and to
classify processes of other users/containers via `/proc`):

```bash
sudo cp /home/tim/dev/gpumonitor/gpu-boinc-guard.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-boinc-guard.service
```

Watch it live:

```bash
journalctl -u gpu-boinc-guard -f
```

Test manually first (as root, dry run):

```bash
sudo env GPU_MONITOR_DRY_RUN=1 GPU_MONITOR_INTERVAL=5 \
  python3 /home/tim/dev/gpumonitor/gpu_boinc_guard.py
```

## Uninstall

```bash
sudo systemctl disable --now gpu-boinc-guard.service
sudo rm /etc/systemd/system/gpu-boinc-guard.service
sudo systemctl daemon-reload
```

## License

This project is licensed under the [BSD 3-Clause License](LICENSE).
