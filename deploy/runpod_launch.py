"""Manage RunPod GPU training pods for System-One via RunPod REST v2 API.

Usage:
  python3 deploy/runpod_launch.py --dry-run
  python3 deploy/runpod_launch.py --launch --auto-cheapest
  python3 deploy/runpod_launch.py --launch --gpu "NVIDIA A40" --cloud COMMUNITY
  python3 deploy/runpod_launch.py --cleanup
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RUNPOD_API_BASE = "https://api.runpod.io/v2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
PREFERRED_GPUS = (
    ("NVIDIA A100-SXM4-80GB", 0.45),
    ("NVIDIA A40", 0.85),
    ("NVIDIA GeForce RTX 4090", 0.70),
    ("NVIDIA L40S", 0.65),
)
AUTO_CHEAPEST_ORDER = (
    ("NVIDIA A40", "COMMUNITY"),
    ("NVIDIA A40", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
)
SSH_COMMON_OPTS = (
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=10",
)


def _load_env_value(key_name: str, env_paths: tuple[Path, ...] = (PROJECT_ROOT / ".env",)) -> str | None:
    if os.environ.get(key_name):
        return os.environ[key_name]
    for env_path in env_paths:
        if not env_path.exists():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                val = v.strip().strip("\"'")
                if val:
                    return val
    return None


def _api_request(method: str, path: str, api_key: str, body: dict | None = None) -> dict:
    url = f"{RUNPOD_API_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "system-one-launcher/0.1",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"RunPod API {method} {path} failed ({err.code}): {detail}") from err


def fetch_gpu_catalog(api_key: str) -> list[dict]:
    data = _api_request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD", api_key)
    return list(data.get("gpus", []))


def cmd_dry_run(api_key: str, requested_gpu: str | None) -> int:
    gpus = {g["id"]: g for g in fetch_gpu_catalog(api_key) if g.get("manufacturer") == "NVIDIA"}
    print("=== System-One RunPod GPU Dry Run (no pod created) ===")
    candidates = [(requested_gpu, 0.6)] if requested_gpu else list(PREFERRED_GPUS)

    available_options = 0
    for gpu_id, est_hours in candidates:
        info = gpus.get(gpu_id)
        if not info:
            print(f"  - {gpu_id}: NOT FOUND in catalog")
            continue
        avail = info.get("availability", "NONE")
        mem = info.get("memory", 0)
        price = info.get("price") or {}
        sec_p = price.get("secure")
        com_p = price.get("community")
        hourly = sec_p if sec_p is not None else com_p
        est_cost = f"~${hourly * est_hours:.2f}" if hourly is not None else "n/a"
        if avail != "NONE" and mem >= 24:
            available_options += 1
        print(
            f"  - {gpu_id} ({mem}GB, avail={avail}): "
            f"secure=${sec_p if sec_p is not None else 'n/a'}/hr | "
            f"community=${com_p if com_p is not None else 'n/a'}/hr | "
            f"est runtime ~{int(est_hours * 60)}m ({est_cost})"
        )

    if available_options == 0:
        print("ERROR: Zero preferred 24GB+ NVIDIA GPUs currently show availability.", file=sys.stderr)
        return 1
    return 0


def _pick_ssh_key() -> Path:
    ssh_dir = Path.home() / ".ssh"
    for name in ("runpod_ed25519", "id_ed25519", "id_rsa"):
        candidate = ssh_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No SSH private key found in {ssh_dir}")


def _extract_ssh_target(pod: dict) -> tuple[str, int] | None:
    direct = (pod.get("ssh") or {}).get("direct") or {}
    host = direct.get("host") or direct.get("ip")
    port = direct.get("port")
    if host and port:
        return str(host), int(port)
    for p in (pod.get("runtime") or {}).get("ports") or []:
        if p.get("private") == 22 and p.get("ip") and p.get("public"):
            return str(p["ip"]), int(p["public"])
    return None


def _run_ssh(host: str, port: int, ssh_key: Path, remote_cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["ssh", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-p", str(port), f"root@{host}", remote_cmd]
    return subprocess.run(cmd, check=check)


def _wait_for_ssh(host: str, port: int, ssh_key: Path, timeout_s: int = 90) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        res = subprocess.run(
            ["ssh", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-p", str(port), f"root@{host}", "echo ssh-ok"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode == 0 and "ssh-ok" in res.stdout:
            return True
        time.sleep(5)
    return False


def cmd_cleanup(api_key: str) -> int:
    pods = _api_request("GET", "/pods", api_key).get("pods", [])
    targets = [p for p in pods if str(p.get("name", "")).startswith("system-one-")]
    if not targets:
        print("No system-one-* RunPod pods found.")
        return 0
    for p in targets:
        pid = p["id"]
        print(f"Deleting pod {pid} ({p.get('name')}, status={p.get('status')})...")
        _api_request("DELETE", f"/pods/{pid}", api_key)
    print(f"Deleted {len(targets)} pod(s).")
    return 0


def _delete_pod_safe(api_key: str, pod_id: str) -> None:
    try:
        _api_request("DELETE", f"/pods/{pod_id}", api_key)
        print(f"Pod {pod_id} terminated.")
    except Exception as err:
        print(f"WARNING: Failed to delete pod {pod_id}: {err}", file=sys.stderr)


def _provision_ready_pod(
    api_key: str,
    ssh_key: Path,
    gpu_id: str,
    cloud: str,
    pod_env: dict[str, str],
    ssh_wait_s: int = 180,
) -> tuple[str, str, int]:
    pod_name = f"system-one-align4b-{int(time.time())}"
    payload: dict = {
        "name": pod_name,
        "image": DEFAULT_IMAGE,
        "cloud": cloud,
        "gpu": {"id": gpu_id, "count": 1},
        "disk": 40,
        "mounts": {"persistent": {"size": 30, "path": "/workspace"}},
        "ports": ["22/tcp"],
        "startSsh": True,
    }
    if pod_env:
        payload["env"] = pod_env

    print(f"Trying {gpu_id} ({cloud})...")
    pod = _api_request("POST", "/pods", api_key, body=payload)
    pod_id = pod["id"]
    print(f"Created pod id={pod_id} ({gpu_id} {cloud})")

    try:
        ssh_target: tuple[str, int] | None = None
        deadline = time.time() + ssh_wait_s
        while time.time() < deadline:
            cur = _api_request("GET", f"/pods/{pod_id}", api_key)
            status = cur.get("status")
            ssh_target = _extract_ssh_target(cur)
            if status == "RUNNING" and ssh_target is not None:
                break
            print(f"  waiting for pod {pod_id} (status={status})...")
            time.sleep(10)

        if ssh_target is None:
            raise TimeoutError(f"Pod {pod_id} did not expose direct SSH within {ssh_wait_s}s")

        host, port = ssh_target
        print(f"Pod {pod_id} RUNNING at {host}:{port}; verifying sshd...")
        if not _wait_for_ssh(host, port, ssh_key, timeout_s=90):
            raise TimeoutError(f"sshd on pod {pod_id} ({host}:{port}) did not respond within 90s")
        return pod_id, host, port
    except Exception:
        _delete_pod_safe(api_key, pod_id)
        raise


def cmd_launch(api_key: str, gpu_id: str | None, cloud: str, auto_cheapest: bool, keep_pod: bool, task: str = "ofa-commercial") -> int:
    ssh_key = _pick_ssh_key()
    pod_env: dict[str, str] = {}
    hf_token = _load_env_value("HF_TOKEN")
    if hf_token:
        pod_env["HF_TOKEN"] = hf_token

    if task == "ofa-commercial":
        train_script = "deploy/runpod_train_ofa_commercial.sh"
        ckpt_subdir = "ofa-core-150m"
    elif task == "ofa-commercial-mm":
        train_script = "deploy/runpod_train_ofa_commercial_mm.sh"
        ckpt_subdir = "ofa-vision"
    elif task == "ofa-commercial-audio":
        train_script = "deploy/runpod_train_ofa_commercial_audio.sh"
        ckpt_subdir = "ofa-audio"
    else:
        raise ValueError(f"Unsupported task: {task}")

    attempts = list(AUTO_CHEAPEST_ORDER) if auto_cheapest else [(gpu_id or PREFERRED_GPUS[0][0], cloud)]
    pod_id = host = ""
    port = 0
    last_err: Exception | None = None

    for cand_gpu, cand_cloud in attempts:
        try:
            pod_id, host, port = _provision_ready_pod(api_key, ssh_key, cand_gpu, cand_cloud, pod_env)
            print(f"Provisioned ready pod {pod_id} on {cand_gpu} ({cand_cloud})!")
            break
        except Exception as err:
            last_err = err
            print(f"Candidate {cand_gpu} ({cand_cloud}) unavailable/failed: {err}", file=sys.stderr)

    if not pod_id:
        print(f"ERROR: All GPU candidates failed. Last error: {last_err}", file=sys.stderr)
        return 1

    try:
        print(f"Uploading {PROJECT_ROOT} to root@{host}:{port}:/workspace/system-one...")
        tar_proc = subprocess.Popen(
            [
                "tar", "-czf", "-",
                "--exclude=.venv",
                "--exclude=.env",
                "--exclude=.env.*",
                "--exclude=checkpoints",
                "--exclude=data",
                "--exclude=__pycache__",
                "-C", str(PROJECT_ROOT),
                ".",
            ],
            stdout=subprocess.PIPE,
        )
        subprocess.run(
            [
                "ssh", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-p", str(port), f"root@{host}",
                "mkdir -p /workspace/system-one && tar -xzf - -C /workspace/system-one",
            ],
            stdin=tar_proc.stdout,
            check=True,
        )
        if tar_proc.wait() != 0:
            raise RuntimeError("tar archive stream failed")

        if task == "ofa-commercial":
            decide_remote = "/workspace/system-one/data/ofa-commercial/decide"
            jev_train_n = "330000"
            tmp_decide = Path("/tmp/ofa-decide-upload")
            shutil.rmtree(tmp_decide, ignore_errors=True)
            try:
                print(f"Building generic Apache-2.0 Decide splits ({jev_train_n} rows) in {tmp_decide}...")
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "training" / "generate_decide_data.py"),
                        "--out-dir",
                        str(tmp_decide),
                        "--jev-train",
                        jev_train_n,
                        "--jev-val",
                        "2000",
                        "--jev-test",
                        "5000",
                        "--seed",
                        "42",
                    ],
                    check=True,
                )
                print("Streaming generic Decide dataset tarball to pod...")
                dec_tar = subprocess.Popen(["tar", "-czf", "-", "-C", str(tmp_decide), "."], stdout=subprocess.PIPE)
                subprocess.run(
                    [
                        "ssh", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-p", str(port), f"root@{host}",
                        f"mkdir -p {decide_remote} && tar -xzf - -C {decide_remote}",
                    ],
                    stdin=dec_tar.stdout,
                    check=True,
                )
                if dec_tar.wait() != 0:
                    raise RuntimeError("decide tar archive stream failed")
            finally:
                shutil.rmtree(tmp_decide, ignore_errors=True)

        if task in ("ofa-commercial-mm", "ofa-commercial-audio"):
            core_ckpt = PROJECT_ROOT / "checkpoints" / "ofa-core-150m" / "best.pt"
            if not core_ckpt.is_file():
                raise RuntimeError(f"Missing frozen Stage-1 core checkpoint: {core_ckpt}")
            print(f"Uploading frozen Stage-1 core checkpoint {core_ckpt} to pod...")
            _run_ssh(host, port, ssh_key, "mkdir -p /workspace/system-one/checkpoints/ofa-core-150m")
            subprocess.run(
                [
                    "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                    str(core_ckpt),
                    f"root@{host}:/workspace/system-one/checkpoints/ofa-core-150m/best.pt",
                ],
                check=True,
            )

        if task == "ofa-commercial-audio":
            vis_ckpt = PROJECT_ROOT / "checkpoints" / "ofa-vision" / "best.pt"
            if not vis_ckpt.is_file():
                raise RuntimeError(f"Missing frozen Stage-2 vision checkpoint: {vis_ckpt}")
            print(f"Uploading frozen Stage-2 vision checkpoint {vis_ckpt} (shared MultimodalBridge) to pod...")
            _run_ssh(host, port, ssh_key, "mkdir -p /workspace/system-one/checkpoints/ofa-vision")
            subprocess.run(
                [
                    "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                    str(vis_ckpt),
                    f"root@{host}:/workspace/system-one/checkpoints/ofa-vision/best.pt",
                ],
                check=True,
            )

        out_local = PROJECT_ROOT / "checkpoints" / ckpt_subdir
        out_local.mkdir(parents=True, exist_ok=True)
        print(f"Running {train_script} on pod (logging to /workspace/system-one/train.log)...")
        try:
            _run_ssh(
                host,
                port,
                ssh_key,
                f"set -o pipefail; cd /workspace/system-one && bash {shlex.quote(train_script)} 2>&1 | tee train.log",
            )
        except Exception:
            print("Training failed partway; attempting best-effort recovery of checkpoints and train.log...", file=sys.stderr)
            for remote_p, local_p in (
                (f"/workspace/system-one/checkpoints/{ckpt_subdir}/best.pt", out_local / "best.pt"),
                ("/workspace/system-one/train.log", out_local / "train.log"),
            ):
                subprocess.run(
                    [
                        "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                        f"root@{host}:{shlex.quote(remote_p)}",
                        str(local_p),
                    ],
                    check=False,
                )
            raise

        for fname in ("best.pt", "eval_report.json"):
            subprocess.run(
                [
                    "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                    f"root@{host}:{shlex.quote(f'/workspace/system-one/checkpoints/{ckpt_subdir}/' + fname)}",
                    str(out_local / fname),
                ],
                check=True,
            )

        if task == "ofa-commercial":
            for fname in ("heads.pt", "backbone.fp16.onnx", "onnx_report.json"):
                subprocess.run(
                    [
                        "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                        f"root@{host}:{shlex.quote(f'/workspace/system-one/checkpoints/{ckpt_subdir}/' + fname)}",
                        str(out_local / fname),
                    ],
                    check=True,
                )
            (out_local / "backbone.int8.onnx").unlink(missing_ok=True)
            for dname in ("tokenizer", "onnx_heads"):
                shutil.rmtree(out_local / dname, ignore_errors=True)
                subprocess.run(
                    [
                        "scp", "-r", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                        f"root@{host}:{shlex.quote(f'/workspace/system-one/checkpoints/{ckpt_subdir}/' + dname)}",
                        str(out_local),
                    ],
                    check=True,
                )
            print(f"Downloaded unified OFA CPU + Browser FP16 ONNX bundle to {out_local}")

        if task in ("ofa-commercial", "ofa-commercial-mm", "ofa-commercial-audio"):
            core_local = PROJECT_ROOT / "checkpoints" / "ofa-core-150m"
            core_local.mkdir(parents=True, exist_ok=True)
            if task in ("ofa-commercial-mm", "ofa-commercial-audio"):
                for fname in ("heads.pt", "backbone.fp16.onnx", "onnx_report.json"):
                    subprocess.run(
                        [
                            "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                            f"root@{host}:{shlex.quote('/workspace/system-one/checkpoints/ofa-core-150m/' + fname)}",
                            str(core_local / fname),
                        ],
                        check=True,
                    )
                (core_local / "backbone.int8.onnx").unlink(missing_ok=True)
                for dname in ("tokenizer", "onnx_heads"):
                    shutil.rmtree(core_local / dname, ignore_errors=True)
                    subprocess.run(
                        [
                            "scp", "-r", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                            f"root@{host}:{shlex.quote('/workspace/system-one/checkpoints/ofa-core-150m/' + dname)}",
                            str(core_local),
                        ],
                        check=True,
                    )
            vis_local = PROJECT_ROOT / "checkpoints" / "ofa-vision"
            vis_local.mkdir(parents=True, exist_ok=True)
            vis_files = ("vision_encoder.fp16.onnx", "video_pooler.onnx", "vision_adapters.pt", "onnx_report.json")
            if task != "ofa-commercial-audio":
                vis_files = ("best.pt", "eval_report.json") + vis_files
            for fname in vis_files:
                subprocess.run(
                    [
                        "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                        f"root@{host}:{shlex.quote('/workspace/system-one/checkpoints/ofa-vision/' + fname)}",
                        str(vis_local / fname),
                    ],
                    check=True,
                )
            shutil.rmtree(vis_local / "onnx_bridge", ignore_errors=True)
            subprocess.run(
                [
                    "scp", "-r", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                    f"root@{host}:/workspace/system-one/checkpoints/ofa-vision/onnx_bridge",
                    str(vis_local),
                ],
                check=True,
            )
            aud_local = PROJECT_ROOT / "checkpoints" / "ofa-audio"
            aud_local.mkdir(parents=True, exist_ok=True)
            for fname in ("best.pt", "eval_report.json", "audio_encoder.fp16.onnx", "audio_adapters.pt", "onnx_report.json"):
                subprocess.run(
                    [
                        "scp", "-i", str(ssh_key), *SSH_COMMON_OPTS, "-P", str(port),
                        f"root@{host}:{shlex.quote('/workspace/system-one/checkpoints/ofa-audio/' + fname)}",
                        str(aud_local / fname),
                    ],
                    check=True,
                )
            print(f"Downloaded ALL 3 fresh commercial-safe OFA bundles to {core_local}, {vis_local}, and {aud_local}")

        print(f"Downloaded checkpoints/{ckpt_subdir} artifacts to {out_local}")
        return 0
    finally:
        if keep_pod:
            print(f"--keep-pod set; leaving pod {pod_id} running.")
        else:
            print(f"Terminating pod {pod_id}...")
            _delete_pod_safe(api_key, pod_id)


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch or dry-run System-One RunPod GPU training.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Inspect live GPU stock/prices without creating a pod.")
    mode.add_argument("--launch", action="store_true", help="Provision pod, train model, download best.pt, and delete pod.")
    mode.add_argument("--cleanup", action="store_true", help="Delete any leftover system-one-* pods.")
    ap.add_argument("--task", choices=["ofa-commercial", "ofa-commercial-mm", "ofa-commercial-audio"], default="ofa-commercial")
    ap.add_argument("--gpu", default=None, help="RunPod GPU id (ignored if --auto-cheapest is passed).")
    ap.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default="SECURE")
    ap.add_argument("--auto-cheapest", action="store_true", help="Try cheapest working GPUs in order (A40 Comm -> A40 Sec -> 4090 Comm -> 4090 Sec).")
    ap.add_argument("--keep-pod", action="store_true", help="Keep pod alive after completion (default terminates).")
    args = ap.parse_args()

    api_key = _load_env_value("RUNPOD_API_KEY")
    if not api_key:
        print("ERROR: RUNPOD_API_KEY not found in environment or local .env", file=sys.stderr)
        return 2

    if args.dry_run:
        return cmd_dry_run(api_key, args.gpu)
    if args.cleanup:
        return cmd_cleanup(api_key)
    return cmd_launch(api_key, args.gpu, args.cloud, args.auto_cheapest, args.keep_pod, args.task)


if __name__ == "__main__":
    raise SystemExit(main())
