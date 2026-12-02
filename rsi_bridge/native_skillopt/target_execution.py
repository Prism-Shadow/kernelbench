#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pyyaml>=6.0",
# ]
# ///
"""
Official RSI (`skillopt`, `skilladam`, `rrsi`) × Multi-Harness Runner for KernelBench on Harbor.

Executes genuine RSI optimization loops via Harbor 0.23.0 (`uvx --from harbor==0.23.0 harbor run` or `harbor run`)
with zero hardcoded skill patches:
  1. `skillopt`  (`@penguinharness/skillopt-rsi-toolkit`: trajectory reflection + merge/rank + cosine edit budget L_t + slow/meta update)
  2. `skilladam` (`@penguinharness/skilladam-rsi-toolkit`: Stage-0 no-Skill initializer + Evolving Issue Tracker [EIT] + variance-adaptive hunk budget)
  3. `rrsi`      (`@penguinharness/rrsi-rsi-toolkit`: H_0 structured harness + noise calibration + Three-Lens Analyst + Proposer + Anti-Leakage Critic + Algorithm 2 selection + Pruner)

Supports 5 Agent Harnesses:
  - `penguin`     (`penguin_agent:PenguinAgent`)
  - `dsh`         (`dsh_agent:DSHAgent`)
  - `codex`       (`codex_agent:CodexAgent`)
  - `claude-code` (`claude_code_agent:ClaudeCodeAgent`)
  - `pi`          (`pi_agent:PiAgent`)

Supports both GPU allocation modes:
  - Scenario A (per-experiment GPU pinning): `--gpus 2` or `KB_GPU_ID=2` (defaults to `--gpus 0` single-GPU serial)
  - Scenario B (intra-experiment multi-GPU task pool): `--gpus 0,1,2,3`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from official_rsi_engines import (
    LLMOptimizerClient,
    RRSI_STRUCTURAL_COMPONENTS,
    SLOW_END_TAG,
    SLOW_START_TAG,
    build_rrsi_h0_files,
    extract_trial_evidence,
    package_multi_file_state_tar,
    rrsi_algorithm2_select,
    rrsi_calibrate_noise_band,
    run_rrsi_round_propose_and_screen,
    run_skilladam_initialize,
    run_skilladam_propose,
    run_skilladam_update_eit,
    run_skillopt_slow_update,
    run_skillopt_step,
    skilladam_variance_and_budget,
)

HARNESS_IMPORT_PATHS: dict[str, str] = {
    "penguin": "penguin_agent:PenguinAgent",
    "codex": "codex_agent:CodexAgent",
    "claude-code": "claude_code_agent:ClaudeCodeAgent",
    "dsh": "dsh_agent:DSHAgent",
    "pi": "pi_agent:PiAgent",
}

# Set once by main; the default preserves the original serial execution path.
PREPARE_WORKERS = 1

INITIAL_BASE_SKILL_MD = f"""---
name: kernelbench-optimization
description: "Baseline GPU kernel optimization workflow for NVIDIA A100 (sm_80) / H100 (sm_90) on KernelBench."
version: 2026.11.27.0
---

# KernelBench GPU Kernel Optimization Skill (v0 — Baseline)

1. Run `kb-eval info` first to inspect tensor shapes, data types, and reference PyTorch Eager latency on the active GPU.
2. Write custom GPU kernels in `/workspace/model_new.py` (`class ModelNew(nn.Module)`) using either inline CUDA C++ (`load_inline`) or Triton (`@triton.jit`).
3. Verify compilation and numerical correctness with `kb-eval compile` and `kb-eval check`, then benchmark with `kb-eval bench`.

{SLOW_START_TAG}
## Consolidated Slow-Update Guidance
- Keep `nn.Parameter` names and shapes aligned with `Model` so state dicts load cleanly across verification seeds.
{SLOW_END_TAG}
"""


@dataclass
class TrialMeasurement:
    task_slug: str
    reward: float
    score_100: float
    compiled: bool
    correctness: bool
    fast_0: int
    fast_1: int
    fast_2: int
    speedup_eager: float
    ref_eager_ms: float
    kernel_ms: float
    n_input_tokens: int
    n_output_tokens: int
    cost_usd: float | None
    wall_seconds: float
    trial_dir: str
    n_cache_tokens: int = 0
    llm_calls: int = 0
    error: str | None = None
    agent_ran: bool = True
    infra_error: str | None = None
    ref_peak_vram_mb: float = 0.0
    kernel_peak_vram_mb: float = 0.0
    peak_gpu_util_pct: float = 0.0
    mean_gpu_util_pct: float = 0.0
    peak_mem_util_pct: float = 0.0
    peak_vram_used_mb: float = 0.0
    queue_wait_seconds: float = 0.0
    active_wall_seconds: float | None = None


def package_agent_state_tar(skill_markdown: str, agents_markdown: str, out_tar_path: Path) -> Path:
    """Create a PenguinHarness / Cross-Harness compatible `agent_state.tar.gz`."""
    return package_multi_file_state_tar(
        {
            "AGENTS.md": agents_markdown,
            "skills/kernelbench-optimization/SKILL.md": skill_markdown,
        },
        out_tar_path,
    )


def harbor_trial_name_prefix(task_slug: str) -> str:
    """Mirror Harbor 0.23's task-name component in generated trial names."""
    return task_slug[:32].rstrip("_-")


def aggregate_measurements(trials: list[TrialMeasurement]) -> dict[str, Any]:
    if not trials:
        return {
            "n_tasks": 0,
            "mean_reward": 0.0,
            "mean_score_100": 0.0,
            "compiled_rate": 0.0,
            "correctness_rate_fast_0": 0.0,
            "fast_1_rate": 0.0,
            "fast_2_rate": 0.0,
            "geometric_mean_speedup_eager": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cache_tokens": 0,
            "total_llm_calls": 0,
            "total_cost_usd": 0.0,
            "total_wall_seconds": 0.0,
        }
    n = len(trials)
    speedups = [max(t.speedup_eager, 1e-4) for t in trials if t.correctness and t.speedup_eager > 0]
    geo_speedup = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    priced_costs = [t.cost_usd for t in trials if t.cost_usd is not None]
    total_cost: float | None = round(sum(priced_costs), 6) if priced_costs else None
    return {
        "n_tasks": n,
        "mean_reward": round(sum(t.reward for t in trials) / n, 6),
        "mean_score_100": round(sum(t.score_100 for t in trials) / n, 2),
        "compiled_rate": round(sum(1 for t in trials if t.compiled) / n, 4),
        "correctness_rate_fast_0": round(sum(t.fast_0 for t in trials) / n, 4),
        "fast_1_rate": round(sum(t.fast_1 for t in trials) / n, 4),
        "fast_2_rate": round(sum(t.fast_2 for t in trials) / n, 4),
        "geometric_mean_speedup_eager": round(geo_speedup, 4),
        "total_input_tokens": sum(t.n_input_tokens for t in trials),
        "total_output_tokens": sum(t.n_output_tokens for t in trials),
        "total_cache_tokens": sum(t.n_cache_tokens for t in trials),
        "total_llm_calls": sum(t.llm_calls for t in trials),
        "total_cost_usd": total_cost,
        "cost_priced": all(t.cost_usd is not None for t in trials),
        "total_wall_seconds": round(sum(t.wall_seconds for t in trials), 2),
        "total_queue_wait_seconds": round(sum(t.queue_wait_seconds for t in trials), 2),
        "total_active_wall_seconds": (round(sum(t.active_wall_seconds for t in trials), 2)
                                      if all(t.active_wall_seconds is not None for t in trials) else None),
        "peak_gpu_util_pct": round(max((t.peak_gpu_util_pct for t in trials), default=0.0), 1),
        "peak_mem_util_pct": round(max((t.peak_mem_util_pct for t in trials), default=0.0), 1),
        "peak_vram_used_mb": round(max((t.peak_vram_used_mb for t in trials), default=0.0), 1),
        "max_kernel_peak_vram_mb": round(max((t.kernel_peak_vram_mb for t in trials), default=0.0), 2),
        "per_task": [asdict(t) for t in trials],
    }


def parse_duration_sec(raw: str | None) -> int | None:
    if not raw:
        return None
    s = raw.strip().lower()
    if s in ("unlimited", "task"):
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smh]?)", s)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"s": 1, "m": 60, "h": 3600}[unit]
    return max(60, int(round(val * mult)))


def _task_agent_timeout_sec(task_dir: Path) -> float:
    toml_path = task_dir / "task.toml"
    if toml_path.is_file():
        m = re.search(r"(?ms)^\[agent\][^\[]*?timeout_sec\s*=\s*([0-9.]+)", toml_path.read_text(encoding="utf-8"))
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return 1800.0


class GPUSampler:
    """Lightweight background nvidia-smi sampler for peak GPU SM utilization & VRAM during a Harbor trial."""

    def __init__(self, gpu_id: str, interval_sec: float = 1.0) -> None:
        self.gpu_id = str(gpu_id)
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.gpu_utils: list[float] = []
        self.mem_utils: list[float] = []
        self.vram_mbs: list[float] = []

    def start(self) -> None:
        def _loop() -> None:
            while not self._stop.is_set():
                try:
                    proc = subprocess.run(
                        [
                            "nvidia-smi",
                            f"--id={self.gpu_id}",
                            "--query-gpu=utilization.gpu,utilization.memory,memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=2,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                        if len(parts) >= 3:
                            self.gpu_utils.append(float(parts[0]))
                            self.mem_utils.append(float(parts[1]))
                            self.vram_mbs.append(float(parts[2]))
                except Exception:
                    pass
                self._stop.wait(self.interval_sec)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return {
            "peak_gpu_util_pct": round(max(self.gpu_utils), 1) if self.gpu_utils else 0.0,
            "mean_gpu_util_pct": round(sum(self.gpu_utils) / len(self.gpu_utils), 1) if self.gpu_utils else 0.0,
            "peak_mem_util_pct": round(max(self.mem_utils), 1) if self.mem_utils else 0.0,
            "peak_vram_used_mb": round(max(self.vram_mbs), 1) if self.vram_mbs else 0.0,
            "samples": len(self.gpu_utils),
        }


def resolve_harbor_cmd_prefix(harbor_bin: str | None) -> list[str]:
    """Return the Harbor invocation command (prefers uvx/harbor installed by uv)."""
    if harbor_bin:
        if harbor_bin.strip().startswith("uvx "):
            return harbor_bin.strip().split()
        return [harbor_bin]
    local_harbor = Path.home() / ".local" / "bin" / "harbor"
    if local_harbor.is_file():
        return [str(local_harbor)]
    which_harbor = shutil.which("harbor")
    if which_harbor:
        return [which_harbor]
    which_uvx = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")
    if Path(which_uvx).is_file():
        return [which_uvx, "--from", "harbor==0.23.0", "harbor"]
    return ["harbor"]


def resolve_install_bundle(penguin_version: str) -> str | None:
    """Locate an offline Penguin CLI bundle if present on the host."""
    env_bundle = os.environ.get("KB_INSTALL_BUNDLE")
    if env_bundle and Path(env_bundle).is_file():
        return str(Path(env_bundle).resolve())
    for candidate in (
        Path.home() / "workspace" / "cache" / "bundles" / f"penguin-{penguin_version}-linux-x64.tar.gz",
        Path.cwd() / "bundles" / f"penguin-{penguin_version}-linux-x64.tar.gz",
    ):
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def run_harbor_trial(
    *,
    harbor_bin: str | None,
    data_repo_dir: Path,
    split_name: str,
    task_slug: str,
    harness: str,
    model_name: str,
    thinking: str,
    penguin_version: str,
    run_timeout: str,
    max_turns: int,
    agent_state_tar: Path | None,
    jobs_dir: Path,
    job_name: str,
    gpu_id: str = "0",
) -> TrialMeasurement:
    prefetch_context = None
    if PREPARE_WORKERS > 1:
        from prefetch_scheduler import current_context, execute_harbor_command
        prefetch_context = current_context()
        if prefetch_context is None:
            raise RuntimeError("Parallel preparation requires a managed FIFO task context")
    bench_id = f"penguinharness-benchmark-kernelbench-{split_name}"
    canonical_tasks_path = data_repo_dir / "canonical_tasks"
    if (canonical_tasks_path / task_slug).exists():
        tasks_path = canonical_tasks_path
    else:
        tasks_path = data_repo_dir / bench_id / "tasks"
    compose_path = data_repo_dir / "docker" / "gpu-compose.yaml"
    agent_import = HARNESS_IMPORT_PATHS[harness]
    task_default_timeout = _task_agent_timeout_sec(tasks_path / task_slug)
    soft_timeout_sec = parse_duration_sec(run_timeout)

    cmd = [
        *resolve_harbor_cmd_prefix(harbor_bin),
        "run",
        "-p",
        str(tasks_path),
        "-i",
        task_slug,
        "-a",
        agent_import,
        "-m",
        model_name,
        "--extra-docker-compose",
        str(compose_path),
        "--agent-setup-timeout-multiplier",
        "2.5",
        "-k",
        "1",
        "-n",
        "1",
        "--job-name",
        job_name,
        "-o",
        str(jobs_dir),
        "-y",
    ]
    if soft_timeout_sec is not None and task_default_timeout > 0:
        target_hard_sec = float(soft_timeout_sec + 480) if harness == "penguin" else float(soft_timeout_sec)
        mult = max(0.1, round(target_hard_sec / task_default_timeout, 4))
        cmd.extend(["--agent-timeout-multiplier", str(mult)])

    if harness == "penguin":
        budget_note = (
            f"Turn budget: you have at most {max_turns} LLM requests (within {run_timeout}) for this task. "
            f"Write a working `/workspace/model_new.py` (`class ModelNew(nn.Module)`) early (within your first 4 requests), "
            f"use only `kb-eval submit /workspace/model_new.py` for combined metered compilation/correctness/timing feedback, and keep `/workspace/model_new.py` valid. Every submit, including a failed or identical-source submit, consumes one stage candidate slot."
        )
        cmd.extend(
            [
                "--ak",
                f"thinking={thinking}",
                "--ak",
                f"penguin_version={penguin_version}",
                "--ak",
                f"run_timeout={run_timeout}",
                "--ak",
                f"max_turns={max_turns}",
                "--ak",
                f"time_budget_note={budget_note}",
            ]
        )
        bundle = resolve_install_bundle(penguin_version)
        if bundle:
            cmd.extend(["--ak", f"install_bundle={bundle}"])
    elif harness == "codex":
        codex_note = (
            f"Time budget: your run is stopped after {run_timeout} of wall-clock time; whatever `/workspace/model_new.py` holds at that point is graded. "
            f"Write a working `/workspace/model_new.py` (`class ModelNew(nn.Module)`) early and verify it with `kb-eval check && kb-eval bench` before further tuning."
        )
        cmd.extend(["--ak", f"max_turns={max_turns}", "--ak", f"time_budget_note={codex_note}"])
    elif harness in ("dsh", "claude-code", "pi"):
        cmd.extend(["--ak", f"max_turns={max_turns}"])

    if agent_state_tar is not None:
        cmd.extend(["--ak", f"agent_state_tar={agent_state_tar}"])

    env = os.environ.copy()
    env["KB_GPU_ID"] = str(gpu_id)
    adapter_dirs: list[str] = [str(data_repo_dir / "adapters")]
    if env.get("ADAPTER_DIR"):
        for p in env["ADAPTER_DIR"].split(":"):
            if p and p not in adapter_dirs:
                adapter_dirs.append(p)
    for fallback_dir in (
        str(data_repo_dir.parent / "penguin-harness-benchmark" / "agents"),
        str(Path.home() / "workspace" / "repos" / "penguin-harness-benchmark" / "agents"),
    ):
        if Path(fallback_dir).is_dir() and fallback_dir not in adapter_dirs:
            adapter_dirs.append(fallback_dir)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join(adapter_dirs + ([existing_py] if existing_py else []))

    # Harbor truncates task names and then strips a trailing '-'/'_' before
    # adding its random suffix. Mirror that naming rule exactly; otherwise a
    # successful long-slug trial can be mistaken for a missing directory.
    trial_prefix = harbor_trial_name_prefix(task_slug)
    job_folder = jobs_dir / job_name
    existing_trials = sorted(job_folder.glob(f"{trial_prefix}__*")) if job_folder.exists() else []
    gpu_tel: dict[str, float] = {}
    if existing_trials and (existing_trials[-1] / "verifier" / "reward.json").is_file():
        if prefetch_context is not None:
            raise RuntimeError("Prefetch forbids cached Harbor jobs; import completed immutable stages before scheduling")
        print(f"  [Harbor][GPU {gpu_id}] Reusing completed trial in {job_name} ...")
        wall_sec = 0.0
        tel_file = existing_trials[-1] / "gpu_telemetry.json"
        if tel_file.is_file():
            try:
                gpu_tel = json.loads(tel_file.read_text(encoding="utf-8"))
            except Exception:
                gpu_tel = {}
    else:
        t0 = time.time()
        print(f"  [Harbor][GPU {gpu_id}] Running {harness} ({model_name}) on {split_name}/{task_slug} -> job={job_name} ...")
        if prefetch_context is not None:
            execute_harbor_command(
                cmd, cwd=str(data_repo_dir), env=env,
                sampler_factory=lambda: GPUSampler(gpu_id=gpu_id, interval_sec=1.0),
            )
            gpu_tel = dict(prefetch_context.telemetry)
        else:
            sampler = GPUSampler(gpu_id=gpu_id, interval_sec=1.0)
            sampler.start()
            try:
                subprocess.run(cmd, cwd=str(data_repo_dir), env=env, check=False)
            finally:
                gpu_tel = sampler.stop()
        wall_sec = round(time.time() - t0, 2)

    trial_dirs = sorted(job_folder.glob(f"{trial_prefix}__*")) if job_folder.exists() else []
    res_data: dict[str, Any] = {}
    if trial_dirs:
        res_file_pre = trial_dirs[-1] / "result.json"
        if res_file_pre.exists():
            try:
                res_data = json.loads(res_file_pre.read_text(encoding="utf-8"))
            except Exception:
                res_data = {}

    def _detect_infra_failure(t_dirs: list[Path], r_data: dict[str, Any]) -> str | None:
        if not t_dirs:
            return "Trial directory not produced"
        agent_exec = r_data.get("agent_execution") or {}
        agent_res_local = r_data.get("agent_result") or {}
        agent_meta_local = agent_res_local.get("metadata") or {}
        status = str(agent_meta_local.get("status") or "")
        exc_info = str(r_data.get("exception_info") or "")
        if "address pools have been fully subnetted" in exc_info or "non-overlapping IPv4 address pool" in exc_info:
            return "Docker IPv4 address pool exhausted"
        if status in ("server_failed", "config_failed"):
            return f"Agent startup {status}"
        if not (t_dirs[-1] / "verifier" / "reward.json").is_file() and not agent_exec.get("started_at"):
            return exc_info[:240] if exc_info else "Agent execution never started"
        return None

    infra_err = _detect_infra_failure(trial_dirs, res_data)
    # Candidate10 never resets a target stage after an infrastructure error.
    # Even a startup failure can have an unknown charged request/attempt; retain
    # its original artifacts and let the bridge fail closed for explicit review.

    if not trial_dirs:
        return TrialMeasurement(
            task_slug=task_slug,
            reward=0.0,
            score_100=0.0,
            compiled=False,
            correctness=False,
            fast_0=0,
            fast_1=0,
            fast_2=0,
            speedup_eager=0.0,
            ref_eager_ms=0.0,
            kernel_ms=0.0,
            n_input_tokens=0,
            n_output_tokens=0,
            cost_usd=0.0,
            wall_seconds=wall_sec,
            trial_dir=str(job_folder),
            error=infra_err or "Trial directory not produced",
            agent_ran=False,
            infra_error=infra_err or "Trial directory not produced",
            queue_wait_seconds=prefetch_context.queue_wait_seconds if prefetch_context else 0.0,
            active_wall_seconds=round(max(0.0, wall_sec - prefetch_context.queue_wait_seconds), 2) if prefetch_context else None,
        )

    t_dir = trial_dirs[-1]
    tel_path = t_dir / "gpu_telemetry.json"
    if gpu_tel and not tel_path.exists():
        try:
            tel_path.write_text(json.dumps(gpu_tel, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
    elif not gpu_tel and tel_path.is_file():
        try:
            gpu_tel = json.loads(tel_path.read_text(encoding="utf-8"))
        except Exception:
            gpu_tel = {}
    res_file = t_dir / "result.json"
    kb_file = t_dir / "verifier" / "kernelbench_metrics.json"
    if not res_data and res_file.exists():
        res_data = json.loads(res_file.read_text(encoding="utf-8"))
    kb_data = json.loads(kb_file.read_text(encoding="utf-8")) if kb_file.exists() else {}

    rewards = ((res_data.get("verifier_result") or {}).get("rewards") or {})
    reward = float(rewards.get("reward", kb_data.get("reward", 0.0)) or 0.0)
    agent_res = res_data.get("agent_result") or {}
    agent_meta = agent_res.get("metadata") or {}
    if wall_sec == 0.0 and agent_meta.get("wall_seconds"):
        wall_sec = round(float(agent_meta["wall_seconds"]), 2)
    llm_calls = int(agent_meta.get("llm_calls") or agent_meta.get("turns") or agent_meta.get("requests") or 0)
    if llm_calls == 0:
        traj_file = t_dir / "agent" / "trajectory.json"
        dsh_events = t_dir / "agent" / "dsh_events.jsonl"
        if traj_file.exists():
            try:
                traj_data = json.loads(traj_file.read_text(encoding="utf-8"))
                llm_calls = sum(
                    1
                    for step in (traj_data.get("steps") or [])
                    if isinstance(step, dict) and step.get("source") == "agent"
                )
            except Exception:
                pass
        elif dsh_events.exists():
            llm_calls = sum(
                1 for line in dsh_events.read_text(encoding="utf-8", errors="replace").splitlines() if '"assistant":' in line
            )
        elif (t_dir / "agent" / "claude-code.txt").exists():
            cc_text = (t_dir / "agent" / "claude-code.txt").read_text(encoding="utf-8", errors="replace")
            llm_calls = sum(1 for line in cc_text.splitlines() if '"type":"assistant"' in line)
        elif (t_dir / "agent" / "pi.txt").exists():
            pi_text = (t_dir / "agent" / "pi.txt").read_text(encoding="utf-8", errors="replace")
            llm_calls = sum(1 for line in pi_text.splitlines() if '"type":"message_end"' in line and '"role":"assistant"' in line)

    return TrialMeasurement(
        task_slug=task_slug,
        reward=round(reward, 6),
        score_100=round(100.0 * reward, 2),
        compiled=bool(kb_data.get("compiled", False)),
        correctness=bool(kb_data.get("correctness", False)),
        fast_0=int(kb_data.get("fast_0", 0)),
        fast_1=int(kb_data.get("fast_1", 0)),
        fast_2=int(kb_data.get("fast_2", 0)),
        speedup_eager=float(kb_data.get("speedup_eager", 0.0)),
        ref_eager_ms=float(kb_data.get("ref_eager_ms", 0.0)),
        kernel_ms=float(kb_data.get("kernel_ms", 0.0)),
        n_input_tokens=int(agent_res.get("n_input_tokens") or 0),
        n_output_tokens=int(agent_res.get("n_output_tokens") or 0),
        cost_usd=float(agent_res["cost_usd"]) if agent_res.get("cost_usd") is not None else None,
        wall_seconds=wall_sec,
        trial_dir=str(t_dir),
        n_cache_tokens=int(agent_res.get("n_cache_tokens") or 0),
        llm_calls=llm_calls,
        error=kb_data.get("error") or infra_err,
        agent_ran=(infra_err is None),
        infra_error=infra_err,
        ref_peak_vram_mb=float(kb_data.get("ref_peak_vram_mb") or 0.0),
        kernel_peak_vram_mb=float(kb_data.get("kernel_peak_vram_mb") or 0.0),
        peak_gpu_util_pct=float(gpu_tel.get("peak_gpu_util_pct") or 0.0),
        mean_gpu_util_pct=float(gpu_tel.get("mean_gpu_util_pct") or 0.0),
        peak_mem_util_pct=float(gpu_tel.get("peak_mem_util_pct") or 0.0),
        peak_vram_used_mb=float(gpu_tel.get("peak_vram_used_mb") or 0.0),
        queue_wait_seconds=round(prefetch_context.queue_wait_seconds, 6) if prefetch_context else 0.0,
        active_wall_seconds=round(max(0.0, wall_sec - prefetch_context.queue_wait_seconds), 2) if prefetch_context else None,
    )


def parse_gpu_ids(raw_gpus: str) -> list[str]:
    tokens = [tok.strip() for part in raw_gpus.split(",") for tok in part.split() if tok.strip()]
    return tokens or ["0"]


def apply_api_yaml_config(data_repo_dir: Path, api_config_path: str | None, model_arg: str) -> str:
    """Load host API/KEY.yaml (if present), inject non-placeholder API keys into os.environ, and resolve model alias."""
    candidates: list[Path] = []
    if api_config_path:
        candidates.append(Path(api_config_path).expanduser())
    if os.environ.get("KB_API_KEY_YAML"):
        candidates.append(Path(os.environ["KB_API_KEY_YAML"]).expanduser())
    candidates.extend(
        [
            Path.home() / "workspace" / "API" / "KEY.yaml",
            data_repo_dir / "API" / "KEY.yaml",
            Path.cwd() / "API" / "KEY.yaml",
        ]
    )
    cfg_file = next((p for p in candidates if p.is_file()), None)
    cfg: dict[str, Any] = {}
    if cfg_file is not None:
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            pass

    providers = cfg.get("providers") or {}
    env_map = {
        "penguin-go": "PENGUIN_GO_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "google": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    if isinstance(providers, dict):
        for prov_name, env_var in env_map.items():
            prov_info = providers.get(prov_name)
            if isinstance(prov_info, dict):
                raw_key = str(prov_info.get("api_key") or "").strip()
                if raw_key and not raw_key.startswith("${") and not raw_key.startswith("YOUR_"):
                    os.environ.setdefault(env_var, raw_key)

    builtin_aliases = {
        "deepseek-flash": "penguin-go/deepseek-flash",
        "deepseek-v4.1-flash": "penguin-go/deepseek-flash",
        "deepseek-v4.1-flash-1017": "penguin-go/deepseek-flash",
        "gemini-4-hydrogen": "penguin-go/gemini-4-hydrogen",
        "gpt-6.2-sol": "penguin-go/gpt-6.2-sol",
        "gemini-4-argon": "penguin-go/gemini-4-argon",
        "deepseek-v4-pro": "penguin-go/deepseek-v4-pro",
    }
    models_cfg = cfg.get("models") or {}
    if isinstance(models_cfg, dict) and "/" not in model_arg:
        entry = models_cfg.get(model_arg)
        if isinstance(entry, dict) and entry.get("provider") and entry.get("model_id"):
            return f"{entry['provider']}/{entry['model_id']}"
        for _, m_info in models_cfg.items():
            if isinstance(m_info, dict) and model_arg in (m_info.get("aliases") or []):
                if m_info.get("provider") and m_info.get("model_id"):
                    return f"{m_info['provider']}/{m_info['model_id']}"

    if "/" not in model_arg and model_arg in builtin_aliases:
        return builtin_aliases[model_arg]
    return model_arg


def run_harbor_trials_batch(
    *,
    tasks: list[str],
    gpu_ids: list[str],
    harbor_bin: str | None,
    data_repo_dir: Path,
    split_name: str,
    harness: str,
    model_name: str,
    thinking: str,
    penguin_version: str,
    run_timeout: str,
    max_turns: int,
    agent_state_tar: Path | None,
    jobs_dir: Path,
    job_prefix: str,
) -> list[TrialMeasurement]:
    """Run a batch of independent tasks either serially on 1 GPU (default) or in parallel across a multi-GPU slot pool."""
    if not tasks:
        return []

    def checked(trial: TrialMeasurement) -> TrialMeasurement:
        # The underlying trial already retries infrastructure failures once.
        # Do not turn a broken joint run into hundreds of artificial zero scores.
        if split_name.startswith("local-joint-") and (trial.infra_error or not trial.agent_ran):
            raise RuntimeError(
                f"Joint run stopped after infrastructure failure on {trial.task_slug}: "
                f"{trial.infra_error or trial.error or 'agent did not run'}; artifacts: {trial.trial_dir}"
            )
        return trial

    if PREPARE_WORKERS > 1:
        if harness != "penguin" or len(gpu_ids) != 1:
            raise ValueError("Parallel preparation supports only Penguin on one GPU")
        from prefetch_scheduler import FifoCoordinator, run_prepared_tasks, task_context
        coordinator = FifoCoordinator(jobs_dir.parent / "gpu_leases" / f"{job_prefix}-{uuid.uuid4().hex}")
        results: list[TrialMeasurement | None] = [None] * len(tasks)

        def prepare_one(index: int, task_slug: str) -> None:
            with task_context(coordinator, index):
                result = checked(run_harbor_trial(
                    harbor_bin=harbor_bin, data_repo_dir=data_repo_dir, split_name=split_name,
                    task_slug=task_slug, harness=harness, model_name=model_name, thinking=thinking,
                    penguin_version=penguin_version, run_timeout=run_timeout, max_turns=max_turns,
                    agent_state_tar=agent_state_tar, jobs_dir=jobs_dir,
                    job_name=f"{job_prefix}_{task_slug}", gpu_id=gpu_ids[0],
                ))
                if result.infra_error or not result.agent_ran:
                    raise RuntimeError(f"Prefetched trial failed infrastructure checks: {task_slug}: {result.infra_error}")
                results[index] = result

        run_prepared_tasks(tasks, prepare_one, coordinator=coordinator,
                           control_file=jobs_dir.parent / "schedule-control.json")
        return [result for result in results if result is not None]

    if len(gpu_ids) <= 1:
        gid = gpu_ids[0] if gpu_ids else "0"
        return [
            checked(run_harbor_trial(
                harbor_bin=harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=split_name,
                task_slug=t,
                harness=harness,
                model_name=model_name,
                thinking=thinking,
                penguin_version=penguin_version,
                run_timeout=run_timeout,
                max_turns=max_turns,
                agent_state_tar=agent_state_tar,
                jobs_dir=jobs_dir,
                job_name=f"{job_prefix}_{t}",
                gpu_id=gid,
            ))
            for t in tasks
        ]

    slot_queue: queue.Queue[str] = queue.Queue()
    for gid in gpu_ids:
        slot_queue.put(gid)

    results: list[TrialMeasurement | None] = [None] * len(tasks)

    def _worker(idx: int, task_slug: str) -> None:
        gid = slot_queue.get()
        try:
            results[idx] = checked(run_harbor_trial(
                harbor_bin=harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=split_name,
                task_slug=task_slug,
                harness=harness,
                model_name=model_name,
                thinking=thinking,
                penguin_version=penguin_version,
                run_timeout=run_timeout,
                max_turns=max_turns,
                agent_state_tar=agent_state_tar,
                jobs_dir=jobs_dir,
                job_name=f"{job_prefix}_{task_slug}",
                gpu_id=gid,
            ))
        finally:
            slot_queue.put(gid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        futures = [pool.submit(_worker, i, t) for i, t in enumerate(tasks)]
        try:
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
        except Exception:
            for fut in futures:
                fut.cancel()
            raise

    return [r for r in results if r is not None]


def detect_gpu_hardware_summary(gpu_ids: list[str], trials: list[TrialMeasurement] | None = None) -> str:
    """Detect active GPU hardware dynamically from verifier metrics or nvidia-smi."""
    for tr in trials or []:
        if tr.trial_dir:
            kb_path = Path(tr.trial_dir) / "verifier" / "kernelbench_metrics.json"
            if kb_path.is_file():
                try:
                    kb = json.loads(kb_path.read_text(encoding="utf-8"))
                    g_name = kb.get("gpu_name")
                    cc = kb.get("compute_capability")
                    if g_name:
                        cc_str = f"sm_{str(cc).replace('.', '')}" if cc else "CUDA"
                        return f"{len(gpu_ids)}x {g_name} ({cc_str})"
                except Exception:
                    pass
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if parts and parts[0]:
                drv = f"Driver {parts[1]}" if len(parts) > 1 and parts[1] else "NVIDIA"
                return f"{len(gpu_ids)}x {parts[0]} ({drv})"
    except Exception:
        pass
    return f"{len(gpu_ids)}x NVIDIA GPU"


def resolve_benchmark_tasks(data_repo_dir: Path, bench_arg: str) -> tuple[str, list[str], int | None]:
    """Resolve a Prism-Shadow benchmark ID or split key into (split_label, task_slugs, inferred_level)."""
    clean = bench_arg.strip().rstrip("/")
    if clean.startswith("penguinharness-benchmark-kernelbench-"):
        bench_id = clean
        split_label = clean[len("penguinharness-benchmark-kernelbench-") :]
    else:
        split_label = clean
        bench_id = f"penguinharness-benchmark-kernelbench-{split_label}"

    tasks_dir = data_repo_dir / bench_id / "tasks"
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Benchmark tasks directory not found: {tasks_dir}")
    slugs = sorted(p.name for p in tasks_dir.iterdir() if p.is_dir() and (p / "task.toml").is_file())
    inferred_lvl: int | None = None
    m_lvl = re.match(r"level([123])(?:-|$)", split_label)
    if m_lvl:
        inferred_lvl = int(m_lvl.group(1))
    return split_label, slugs, inferred_lvl


def _dump_yaml(obj: Any) -> str:
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    except Exception:
        return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def _compute_rfc0002_phase_summary(
    attempts_trials: list[list[TrialMeasurement]],
    phase_time: str,
    summary_text: str = "",
) -> dict[str, Any]:
    """Compute RFC-0002 summary.yaml fields strictly from per-attempt TrialMeasurement lists."""
    n_attempt = len(attempts_trials)
    attempt_scores: list[float] = []
    for trials in attempts_trials:
        m = max(len(trials), 1)
        attempt_scores.append(sum(t.score_100 for t in trials) / m)
    score_mean = round(sum(attempt_scores) / max(n_attempt, 1), 2)
    if n_attempt >= 2:
        mean_s = sum(attempt_scores) / n_attempt
        score_std: float | None = round(
            math.sqrt(sum((s - mean_s) ** 2 for s in attempt_scores) / (n_attempt - 1)), 2
        )
    else:
        score_std = None

    task_count = len(attempts_trials[0]) if attempts_trials else 0
    if task_count > 0:
        passed_any = 0
        for i in range(task_count):
            if any(i < len(att) and bool(att[i].fast_0) for att in attempts_trials):
                passed_any += 1
        pass_at_k = round(100.0 * passed_any / task_count, 2)
    else:
        pass_at_k = 0.0

    # Per RFC-0002, summary cost/duration/tokens are single-experiment means across attempts
    # Keep cost=None (null) if any attempt has unpriced usage
    all_priced = all(t.cost_usd is not None for att in attempts_trials for t in att) and bool(attempts_trials)
    att_costs = [sum(float(t.cost_usd or 0.0) for t in att) for att in attempts_trials]
    att_dur_ms = [sum(t.wall_seconds * 1000.0 for t in att) for att in attempts_trials]
    att_in_tok = [sum(t.n_input_tokens for t in att) for att in attempts_trials]
    att_cache_tok = [sum(t.n_cache_tokens for t in att) for att in attempts_trials]
    att_out_tok = [sum(t.n_output_tokens for t in att) for att in attempts_trials]

    out: dict[str, Any] = {
        "time": phase_time,
        "score_mean": score_mean,
        "score_std": score_std,
        "pass@k": pass_at_k,
        "n_attempt": n_attempt,
        "cost": round(sum(att_costs) / max(n_attempt, 1), 6) if all_priced else None,
        "duration_ms": round(sum(att_dur_ms) / max(n_attempt, 1), 2),
        "n_input_tokens": round(sum(att_in_tok) / max(n_attempt, 1), 2) if n_attempt > 1 else int(att_in_tok[0] if att_in_tok else 0),
        "n_cache_tokens": round(sum(att_cache_tok) / max(n_attempt, 1), 2) if n_attempt > 1 else int(att_cache_tok[0] if att_cache_tok else 0),
        "n_output_tokens": round(sum(att_out_tok) / max(n_attempt, 1), 2) if n_attempt > 1 else int(att_out_tok[0] if att_out_tok else 0),
    }
    if summary_text:
        out["summary"] = summary_text
    return out


def _build_rfc0002_attempt_rows(
    trials: list[TrialMeasurement],
    benchmark_id: str,
    phase_time: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for t in trials:
        row: dict[str, Any] = {
            "source": [{"benchmark_id": benchmark_id, "task_id": t.task_slug}],
            "time": phase_time,
            "score": round(float(t.score_100), 2),
            "cost": round(float(t.cost_usd), 6) if t.cost_usd is not None else None,
            "duration_ms": round(float(t.wall_seconds) * 1000.0, 2),
            "n_input_tokens": int(t.n_input_tokens),
            "n_cache_tokens": int(t.n_cache_tokens),
            "n_output_tokens": int(t.n_output_tokens),
        }
        if t.error:
            row["error_reason"] = str(t.error)
        rows.append(row)
    return rows


def export_rfc0002_bundle(
    *,
    export_root: Path,
    experiment_id: str,
    method: str,
    harness: str,
    penguin_version: str,
    model_arg: str,
    thinking: str,
    max_turns: int,
    run_timeout: str,
    regime: str,
    split_mode: str,
    train_benchmark_id: str,
    test_benchmark_id: str,
    steps_history: list[dict[str, Any]],
    test_attempts_trials: list[list[TrialMeasurement]],
    now_utc: str,
    run_metadata: dict[str, Any] | None = None,
) -> Path:
    """Export an experiment in Prism-Shadow RFC-0002 Evaluation format (`meta_info.yaml`, `train-N/`, `test/`)."""
    clean_exp_id = re.sub(r"[^a-zA-Z0-9-]+", "-", experiment_id).strip("-") or "kernelbench-rsi-exp"
    exp_dir = export_root / clean_exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    if "/" in model_arg:
        model_provider, model_name = model_arg.split("/", 1)
    else:
        model_provider, model_name = "unknown", model_arg

    harness_display = {
        "penguin": "PenguinHarness",
        "dsh": "DeepSeek Harness",
        "codex": "OpenAI Codex CLI",
        "claude-code": "Claude Code",
        "pi": "Pi Coding Agent",
    }.get(harness, harness)
    algo_id = f"{method}-rsi-toolkit"

    meta_info: dict[str, Any] = {
        "experiment_id": clean_exp_id,
        "status": "draft",
        "submit_time": now_utc,
        "harness_name": harness_display,
        "harness_version": penguin_version if harness == "penguin" else "0.1.0",
        "harness_setting": {
            "max_turns": max_turns,
            "run_timeout": run_timeout,
            "regime": regime,
            "split_mode": split_mode,
        },
        "model_name": model_name,
        "model_provider": model_provider,
        "thinking_level": thinking,
        "algorithm": algo_id,
        "training_data": [train_benchmark_id],
        "test_data": [test_benchmark_id],
        "author": {"name": "Prism-Shadow", "homepage": "https://github.com/Prism-Shadow"},
    }
    if run_metadata is not None:
        meta_info["run_metadata"] = run_metadata
        if run_metadata.get("benchmark_registration") == "local_joint_unregistered":
            meta_info["benchmark_registration"] = "local_joint_unregistered"
            meta_info["submission_note"] = "Local joint experiment; joint benchmark IDs are not registered RFC-0002 packages."
    (exp_dir / "meta_info.yaml").write_text(_dump_yaml(meta_info), encoding="utf-8")

    # Write train-1/, train-2/, ... for training selection steps (or step 0 if rounds == 0)
    train_steps = [s for s in steps_history if int(s.get("step", 0)) >= 1]
    if not train_steps and steps_history:
        train_steps = [steps_history[0]]

    for idx, st in enumerate(train_steps, start=1):
        phase_dir = exp_dir / f"train-{idx}"
        phase_dir.mkdir(parents=True, exist_ok=True)
        raw_tasks = (st.get("train_metrics") or {}).get("per_task") or []
        trials_obj = [
            TrialMeasurement(
                task_slug=str(it["task_slug"]),
                reward=float(it.get("reward", 0.0)),
                score_100=float(it.get("score_100", 0.0)),
                compiled=bool(it.get("compiled", False)),
                correctness=bool(it.get("correctness", False)),
                fast_0=int(it.get("fast_0", 0)),
                fast_1=int(it.get("fast_1", 0)),
                fast_2=int(it.get("fast_2", 0)),
                speedup_eager=float(it.get("speedup_eager", 0.0)),
                ref_eager_ms=float(it.get("ref_eager_ms", 0.0)),
                kernel_ms=float(it.get("kernel_ms", 0.0)),
                n_input_tokens=int(it.get("n_input_tokens", 0)),
                n_output_tokens=int(it.get("n_output_tokens", 0)),
                cost_usd=float(it["cost_usd"]) if it.get("cost_usd") is not None else None,
                wall_seconds=float(it.get("wall_seconds", 0.0)),
                trial_dir=str(it.get("trial_dir", "")),
                n_cache_tokens=int(it.get("n_cache_tokens", 0)),
                llm_calls=int(it.get("llm_calls", 0)),
                error=it.get("error"),
                ref_peak_vram_mb=float(it.get("ref_peak_vram_mb", 0.0)),
                kernel_peak_vram_mb=float(it.get("kernel_peak_vram_mb", 0.0)),
                peak_gpu_util_pct=float(it.get("peak_gpu_util_pct", 0.0)),
                mean_gpu_util_pct=float(it.get("mean_gpu_util_pct", 0.0)),
                peak_mem_util_pct=float(it.get("peak_mem_util_pct", 0.0)),
                peak_vram_used_mb=float(it.get("peak_vram_used_mb", 0.0)),
            )
            for it in raw_tasks
        ]
        phase_time = str(st.get("completed_at_utc") or now_utc)
        if trials_obj:
            summary_obj = _compute_rfc0002_phase_summary(
                [trials_obj],
                phase_time,
                summary_text=f"Step {st.get('step')} ({st.get('version')}, accepted={st.get('accepted')})",
            )
            (phase_dir / "summary.yaml").write_text(_dump_yaml(summary_obj), encoding="utf-8")
            attempt_rows = _build_rfc0002_attempt_rows(trials_obj, train_benchmark_id, phase_time)
            (phase_dir / "attempt-1.yaml").write_text(_dump_yaml(attempt_rows), encoding="utf-8")

    # Always write test/ phase per RFC-0002
    if test_attempts_trials and any(test_attempts_trials):
        test_dir = exp_dir / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_summary = _compute_rfc0002_phase_summary(
            test_attempts_trials,
            now_utc,
            summary_text=f"Frozen evaluation across {len(test_attempts_trials)} attempt(s).",
        )
        (test_dir / "summary.yaml").write_text(_dump_yaml(test_summary), encoding="utf-8")
        for att_idx, att_trials in enumerate(test_attempts_trials, start=1):
            att_rows = _build_rfc0002_attempt_rows(att_trials, test_benchmark_id, now_utc)
            (test_dir / f"attempt-{att_idx}.yaml").write_text(_dump_yaml(att_rows), encoding="utf-8")

    return exp_dir


def parse_level(value: str) -> int | str:
    if value == "all":
        return value
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("level must be 1, 2, 3, or all") from exc


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_revision(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def resolve_joint_rep35(data_repo_dir: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    """Resolve the committed joint split without an upstream KernelBench checkout."""
    manifest_path = data_repo_dir / "splits" / "rep35_train_rest_test.json"
    manifest_bytes = manifest_path.read_bytes()
    spec = json.loads(manifest_bytes)
    if not isinstance(spec, dict):
        raise ValueError("Joint manifest must be a JSON object")
    expected = {
        "level1-train": 18, "level1-test": 82,
        "level2-train": 8, "level2-test": 92,
        "level3-train": 9, "level3-test": 41,
    }
    if (spec.get("split_mode") != "rep35_train_rest_test"
            or spec.get("regime") != "train_test"
            or spec.get("levels") != [1, 2, 3]):
        raise ValueError("Joint manifest must describe rep35_train_rest_test for levels [1, 2, 3]")
    benches = spec.get("benchmarks")
    if not isinstance(benches, dict) or set(benches) != set(expected):
        raise ValueError("Joint manifest must contain exactly the six Level 1/2/3 train/test partitions")
    if spec.get("summary_counts") != expected:
        raise ValueError("Joint manifest summary_counts must be 18/82, 8/92, 9/41")
    train: list[str] = []
    test: list[str] = []
    for key, count in expected.items():
        rows = benches[key]
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(f"Joint partition {key} must have {count} tasks")
        level = int(key[5])
        is_train = key.endswith("-train")
        slugs: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Invalid task record in {key}")
            slug = row.get("task_slug")
            if (not isinstance(slug, str) or not re.fullmatch(rf"level{level}-\d{{3}}-[a-z0-9-]+", slug)
                    or row.get("level") != level
                    or row.get("in_official_rep35") is not is_train):
                raise ValueError(f"Invalid level/representative membership in {key}: {slug!r}")
            slugs.append(slug)
        if len(set(slugs)) != count:
            raise ValueError(f"Duplicate task in joint partition {key}")
        (train if is_train else test).extend(slugs)
    if len(set(train)) != 35 or len(set(test)) != 215 or set(train) & set(test):
        raise ValueError("Joint train/test must be disjoint with exactly 35/215 unique tasks")
    canonical_dir = data_repo_dir / "canonical_tasks"
    canonical = {
        p.name for p in canonical_dir.iterdir()
        if p.is_dir() and (p / "task.toml").is_file()
    }
    if len(canonical) != 250 or (set(train) | set(test)) != canonical:
        raise ValueError("Joint train/test union must equal all 250 canonical_tasks with task.toml")
    return train, test, {
        "split_manifest": str(manifest_path),
        "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "split_counts_by_level": expected,
        "canonical_task_count": len(canonical),
        "canonical_task_slugs_sha256": hashlib.sha256("\n".join(sorted(canonical)).encode()).hexdigest(),
    }


def resolved_budget(args: argparse.Namespace) -> dict[str, Any]:
    """Describe evaluation calls separately from optimizer calls and wall-time."""
    rounds = max(0, args.rounds)
    if args.method == "skillopt":
        train_batches = 1 + rounds
        optional_batches = max(0, rounds - 1)  # changed slow/meta candidates
    elif args.method == "skilladam":
        train_batches = 2 + rounds  # no-skill Stage 0, initialized skill, candidates
        optional_batches = 0
    else:
        train_batches = max(1, args.calibration_runs) + rounds
        optional_batches = 0
    test_attempts = max(1, args.test_attempts) if args.test_tasks else 0
    task_evaluations = len(args.train_tasks) * train_batches + len(args.test_tasks) * (1 + test_attempts)
    return {
        "rounds": args.rounds,
        "calibration_runs": args.calibration_runs,
        "final_test_attempts": test_attempts,
        "train_task_count": len(args.train_tasks),
        "test_task_count": len(args.test_tasks),
        "train_batches_if_all_candidates_evaluated": train_batches,
        "additional_slow_batches_at_most": optional_batches,
        "baseline_test_batches": int(bool(args.test_tasks)),
        "task_evaluations_if_all_candidates_evaluated": task_evaluations,
        "task_evaluations_including_all_slow_candidates": task_evaluations + len(args.train_tasks) * optional_batches,
        "run_timeout_per_task": args.run_timeout,
        "agent_timeout_seconds_per_task": parse_duration_sec(args.run_timeout),
        "max_turns_per_task": args.max_turns,
        "note": "Candidate screening can skip evaluations. Counts exclude infrastructure retries and optimizer API calls. "
                "Per-task agent limits are not total GPU slot or experiment wall-time limits.",
    }


def main() -> int:
    global PREPARE_WORKERS
    parser = argparse.ArgumentParser(
        description="Run Official RSI Methods (skillopt, skilladam, rrsi) × 5 Harnesses on KernelBench Harbor via uv"
    )
    parser.add_argument("--method", required=True, choices=["skillopt", "skilladam", "rrsi"])
    parser.add_argument("--harness", default="penguin", choices=list(HARNESS_IMPORT_PATHS.keys()))
    parser.add_argument("--model", default="penguin-go/deepseek-flash", help="<provider>/<model_id>")
    parser.add_argument("--thinking", default="max")
    parser.add_argument("--penguin-version", default="0.2.20")
    parser.add_argument("--run-timeout", default=None, help="Wall-clock budget per task (defaults to 15m for Level 1, 25m for Level 2/3)")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--prepare-workers", type=int, choices=[1, 2], default=1,
                        help="Penguin/single-GPU only: prefetch the next task setup while retaining FIFO exclusive agent/verifier execution")
    parser.add_argument("--rounds", type=int, default=1, help="Number of RSI evolution rounds on Train")
    parser.add_argument(
        "--calibration-runs",
        type=int,
        default=1,
        help="Number of repeated H_0 baseline evaluations for RRSI empirical noise calibration (recommended >= 2).",
    )
    parser.add_argument(
        "--regime",
        choices=["auto", "split_train_test", "inplace_self_evolve"],
        default="auto",
        help="Experimental regime: 'split_train_test' (evolve on train, evaluate on held-out test) or 'inplace_self_evolve'",
    )
    parser.add_argument("--level", type=parse_level, choices=[1, 2, 3, "all"], default=1,
                        help="KernelBench level; 'all' runs one joint rep35 train/rest215 test experiment")
    parser.add_argument(
        "--split-mode",
        choices=["manual_tasks", "full_no_split", "rep35_no_split", "rep35_train_rest_test", "stratified", "custom_json"],
        default="manual_tasks",
        help="Automatic split resolution mode via harbor_kit/split_manager.py (or 'manual_tasks' to use --train-tasks / --test-tasks)",
    )
    parser.add_argument("--base-pool", choices=["full", "rep35"], default="rep35")
    parser.add_argument("--train-ratio", type=float, default=0.5)
    parser.add_argument("--sampling", choices=["deterministic", "seeded"], default="deterministic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--custom-split", default=None)
    parser.add_argument("--kernelbench-repo", default="../KernelBench")
    parser.add_argument(
        "--train-benchmark",
        default=None,
        help="Optional Prism-Shadow benchmark ID or split key for training (e.g. penguinharness-benchmark-kernelbench-level1-rep-train)",
    )
    parser.add_argument(
        "--test-benchmark",
        default=None,
        help="Optional Prism-Shadow benchmark ID or split key for held-out testing (e.g. penguinharness-benchmark-kernelbench-level1-rep-test)",
    )
    parser.add_argument("--train-tasks", nargs="+", default=None)
    parser.add_argument("--test-tasks", nargs="*", default=None)
    parser.add_argument("--max-train-tasks", type=int, default=None)
    parser.add_argument("--max-test-tasks", type=int, default=None)
    parser.add_argument("--test-attempts", type=int, default=1, help="Number of repeated attempts for final test evaluation (default: 1; set 3 for RFC-0002)")
    parser.add_argument("--experiment-id", default=None, help="Optional RFC-0002 experiment ID (letters, digits, hyphens)")
    parser.add_argument("--export-rfc0002-dir", default=None, help="Optional directory to write RFC-0002 Evaluation bundle (defaults to <output-dir>/rfc0002)")
    parser.add_argument(
        "--gpus",
        default=os.environ.get("KB_GPU_ID", "0"),
        help=(
            "GPU allocation mode (default: '0', single GPU serial). "
            "Scenario A (pin experiment to specific GPU): '--gpus 2' or 'KB_GPU_ID=2'. "
            "Scenario B (parallel tasks across multiple GPUs in one experiment): '--gpus 0,1,2,3'."
        ),
    )
    parser.add_argument("--data-repo-dir", default=None, help="Path to kernelbench repository root")
    parser.add_argument("--harbor-bin", default=None, help="Path to harbor executable (or 'uvx --from harbor==0.23.0 harbor')")
    parser.add_argument("--api-config", default=None, help="Optional path to host KEY.yaml")
    parser.add_argument("--output-dir", required=True, help="Output directory for RSI artifacts and reports")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write/print resolved tasks, budget and provenance, without API configuration, LLM or GPU work")
    args = parser.parse_args()
    manual_tasks_supplied = args.train_tasks is not None or args.test_tasks is not None
    if args.train_tasks is None:
        args.train_tasks = ["level1-019-relu"]
    if args.test_tasks is None:
        args.test_tasks = ["level1-026-gelu"]
    exp_started_t0 = time.time()
    exp_started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gpu_ids = parse_gpu_ids(args.gpus)
    if args.prepare_workers > 1 and (args.harness != "penguin" or len(gpu_ids) != 1):
        parser.error("--prepare-workers 2 requires Penguin and exactly one GPU")
    PREPARE_WORKERS = args.prepare_workers

    if args.data_repo_dir:
        data_repo_dir = Path(args.data_repo_dir).resolve()
    else:
        data_repo_dir = Path(__file__).resolve().parent.parent

    resolved_train_label: str | None = None
    resolved_test_label: str | None = None
    joint = args.level == "all"
    provenance: dict[str, Any] = {
        "base_git_revision": git_revision(data_repo_dir),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": file_sha256(Path(__file__).resolve()),
    }
    if args.prepare_workers > 1:
        for module_name in ("prefetch_scheduler.py", "gpu_lease_plugin.py"):
            module_path = Path(__file__).resolve().parent / module_name
            if not module_path.is_file():
                parser.error(f"Parallel preparation requires adjacent module: {module_path}")
            provenance[module_name.replace(".py", "_sha256")] = file_sha256(module_path)

    if joint:
        if args.split_mode != "rep35_train_rest_test" or args.regime != "split_train_test":
            parser.error("--level all requires --split-mode rep35_train_rest_test --regime split_train_test")
        if args.train_benchmark or args.test_benchmark or manual_tasks_supplied:
            parser.error("--level all cannot override the manifest with benchmark or task arguments")
        if args.max_train_tasks is not None or args.max_test_tasks is not None:
            parser.error("--level all requires the complete 35/215 split; task truncation is forbidden")
        timeout_match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smh]?)", (args.run_timeout or "").strip().lower())
        if (not timeout_match or not math.isfinite(float(timeout_match.group(1)))
                or float(timeout_match.group(1)) <= 0):
            parser.error("--level all requires an explicit, positive finite --run-timeout")
        if args.rounds < 0 or args.calibration_runs < 1 or args.test_attempts < 1 or args.max_turns < 1:
            parser.error("Joint budgets require rounds >= 0 and calibration-runs/test-attempts/max-turns >= 1")
        try:
            args.train_tasks, args.test_tasks, split_provenance = resolve_joint_rep35(data_repo_dir)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"Cannot resolve joint split: {exc}")
        provenance.update(split_provenance)
        resolved_train_label = "local-joint-rep35-train"
        resolved_test_label = "local-joint-rest215-test"
    elif args.train_benchmark or args.test_benchmark:
        if args.train_benchmark:
            tr_lbl, tr_slugs, tr_lvl = resolve_benchmark_tasks(data_repo_dir, args.train_benchmark)
            args.train_tasks = tr_slugs
            resolved_train_label = tr_lbl
            if tr_lvl is not None:
                args.level = tr_lvl
        if args.test_benchmark:
            te_lbl, te_slugs, _ = resolve_benchmark_tasks(data_repo_dir, args.test_benchmark)
            args.test_tasks = te_slugs
            resolved_test_label = te_lbl
            if args.regime == "auto":
                args.regime = "split_train_test"
        elif args.regime == "auto":
            args.regime = "inplace_self_evolve"
    elif args.split_mode != "manual_tasks":
        harbor_kit_dir = data_repo_dir / "harbor_kit"
        sys.path.insert(0, str(harbor_kit_dir))
        from split_manager import discover_catalog, generate_split_spec  # type: ignore

        kb_source = Path(args.kernelbench_repo)
        if not (kb_source / "KernelBench").exists():
            kb_source = data_repo_dir
        catalog = discover_catalog(kb_source, levels=(args.level,))
        spec = generate_split_spec(
            catalog,
            split_mode=args.split_mode,
            base_pool=args.base_pool,
            train_ratio=args.train_ratio,
            sampling=args.sampling,
            seed=args.seed,
            levels=(args.level,),
            custom_json_path=Path(args.custom_split) if args.custom_split else None,
        )
        benches = spec["benchmarks"]
        if args.split_mode in ("full_no_split", "rep35_no_split"):
            only_key = next(iter(benches.keys()))
            args.train_tasks = [p["task_slug"] for p in benches[only_key]]
            args.test_tasks = []
            resolved_train_label = only_key
            if args.regime == "auto":
                args.regime = "inplace_self_evolve"
        else:
            train_key = next((k for k in benches if k.endswith("-train")), None)
            test_key = next((k for k in benches if k.endswith("-test")), None)
            if train_key:
                args.train_tasks = [p["task_slug"] for p in benches[train_key]]
                resolved_train_label = train_key
            if test_key:
                args.test_tasks = [p["task_slug"] for p in benches[test_key]]
                resolved_test_label = test_key
            if args.regime == "auto":
                args.regime = "split_train_test"

    if args.regime == "inplace_self_evolve":
        args.test_tasks = []
    elif args.regime == "auto":
        args.regime = "split_train_test" if args.test_tasks else "inplace_self_evolve"

    if not args.run_timeout:
        args.run_timeout = "15m" if args.level == 1 else "25m"

    if args.max_train_tasks is not None and args.max_train_tasks > 0:
        args.train_tasks = args.train_tasks[: args.max_train_tasks]
    if args.max_test_tasks is not None and args.max_test_tasks >= 0:
        args.test_tasks = args.test_tasks[: args.max_test_tasks]

    all_task_slugs = sorted(set(args.train_tasks) | set(args.test_tasks))
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_split_label = resolved_train_label or (f"level{args.level}-train" if args.regime == "split_train_test" else f"level{args.level}")
    test_split_label = resolved_test_label or f"level{args.level}-test"
    resolved_run: dict[str, Any] = {
        "schema": "penguinharness-kernelbench-resolved-run/v1",
        "started_at_utc": exp_started_utc,
        "dry_run": args.dry_run,
        "joint_levels": [1, 2, 3] if joint else None,
        "benchmark_registration": "local_joint_unregistered" if joint else "existing_level_protocol",
        "level": args.level,
        "regime": args.regime,
        "split_mode": args.split_mode,
        "method": args.method,
        "harness": args.harness,
        "penguin_version": args.penguin_version,
        "requested_model": args.model,
        "thinking": args.thinking,
        "gpus": gpu_ids,
        "prepare_workers": args.prepare_workers,
        "schedule_control_file": str(out_dir / "schedule-control.json") if args.prepare_workers > 1 else None,
        "scheduling": "fifo_setup_prefetch_exclusive_agent_verifier_cleanup" if args.prepare_workers > 1 else "original",
        "timing_semantics": {
            "wall_seconds": "whole Harbor attempts including setup, GPU queue, agent, verifier and cleanup checks",
            "queue_wait_seconds": "sum of AGENT_START ready-to-acquired admission waits across attempts",
            "active_wall_seconds": "wall_seconds minus queue_wait_seconds; includes preparation, not GPU busy time",
            "agent_budget": "unchanged: queue admission occurs before Harbor agent timer and Penguin run timeout",
        },
        "train_split_label": train_split_label,
        "test_split_label": test_split_label,
        "train_tasks": args.train_tasks,
        "test_tasks": args.test_tasks,
        "budget": resolved_budget(args),
        "provenance": provenance,
    }
    resolved_path = out_dir / "resolved_run.json"
    resolved_path.write_text(json.dumps(resolved_run, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        print(json.dumps(resolved_run, indent=2))
        return 0

    args.model = apply_api_yaml_config(data_repo_dir, args.api_config, args.model)
    resolved_run["resolved_model"] = args.model
    resolved_path.write_text(json.dumps(resolved_run, indent=2) + "\n", encoding="utf-8")
    # Ensure penguin_agent.host_config is importable for LLMOptimizerClient.
    for fallback_dir in (
        data_repo_dir.parent / "penguin-harness-benchmark" / "agents",
        Path.home() / "workspace" / "repos" / "penguin-harness-benchmark" / "agents",
    ):
        if fallback_dir.is_dir() and str(fallback_dir) not in sys.path:
            sys.path.insert(0, str(fallback_dir))

    jobs_dir = out_dir / "harbor_jobs"
    states_dir = out_dir / "states"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    states_dir.mkdir(parents=True, exist_ok=True)
    best_trials: list[TrialMeasurement] = []

    llm = LLMOptimizerClient(args.model)
    base_agents_md = (
        f"# KernelBench Target Agent ({args.harness} · {args.method.upper()})\n\n"
        "Use `kb-eval info`, `kb-eval compile`, `kb-eval check`, `kb-eval bench`, and `kb-eval profile` "
        "to iteratively build and optimize `/workspace/model_new.py` on the active NVIDIA GPU.\n"
    )

    steps_history: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Method 1: Official SkillOpt (`@penguinharness/skillopt-rsi-toolkit`)
    # -----------------------------------------------------------------------
    if args.method == "skillopt":
        current_skill = INITIAL_BASE_SKILL_MD
        v0_tar = package_agent_state_tar(current_skill, base_agents_md, states_dir / "state_v0_baseline.tar.gz")

        print(f"=== [SKILLOPT × {args.harness} · Level {args.level}] Step 0: Evaluating Initial State on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        train_v0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=v0_tar,
            jobs_dir=jobs_dir,
            job_prefix="step0_train",
        )
        best_train_agg = aggregate_measurements(train_v0_trials)
        best_trials = train_v0_trials
        best_skill = current_skill
        best_tar = v0_tar
        best_version = "v0"
        current_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in train_v0_trials]

        steps_history.append(
            {
                "step": 0,
                "version": "v0",
                "curve_kind": "benchmark_score",
                "accepted": True,
                "method_state": {"stage": "initial_skill_evaluation"},
                "train_metrics": best_train_agg,
            }
        )

        rejected_buffer: list[dict[str, Any]] = []
        meta_guidance = "Prioritize fixing compilation, static checker compliance, numerical accuracy, and memory coalescing / occupancy."
        prev_epoch_skill = current_skill
        prev_epoch_evidences = list(current_evidences)

        for r in range(1, args.rounds + 1):
            cand_version = f"v{r}"
            epoch_start_skill = best_skill
            epoch_start_evidences = list(current_evidences)
            cand_skill, step_meta, meta_guidance = run_skillopt_step(
                step_idx=r,
                total_steps=args.rounds,
                current_skill_md=best_skill,
                rollout_evidences=current_evidences,
                rejected_buffer=rejected_buffer,
                meta_guidance=meta_guidance,
                previous_epoch_skill_md=None,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
                allow_slow_update=False,
            )
            cand_tar = package_agent_state_tar(cand_skill, base_agents_md, states_dir / f"state_{cand_version}_candidate.tar.gz")

            print(f"=== [SKILLOPT × {args.harness} · Level {args.level}] Step {r}: Evaluating Fast Candidate {cand_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            cand_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=cand_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step{r}_train",
            )
            cand_agg = aggregate_measurements(cand_trials)
            cand_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in cand_trials]

            accepted = cand_agg["mean_reward"] > best_train_agg["mean_reward"]
            if accepted:
                best_train_agg = cand_agg
                best_trials = cand_trials
                best_skill = cand_skill
                best_tar = cand_tar
                best_version = cand_version
                current_evidences = cand_evidences
            else:
                rejected_buffer.append(
                    {
                        "step": r,
                        "candidate_version": cand_version,
                        "candidate_mean_reward": cand_agg["mean_reward"],
                        "incumbent_mean_reward": best_train_agg["mean_reward"],
                        "edits_summary": step_meta.get("applied_edits_summary") or [],
                        "step_meta": step_meta,
                    }
                )

            steps_history.append(
                {
                    "step": r,
                    "version": cand_version,
                    "completed_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "measurement_role": "selection",
                    "curve_kind": "benchmark_score",
                    "accepted": accepted,
                    "retained_version": best_version,
                    "method_state": step_meta,
                    "train_metrics": cand_agg,
                }
            )

            # Epoch-boundary Slow/Meta consolidation from round 2 onward, gated by the same strict selection rule
            if r >= 2:
                slow_version = f"v{r}_slow"
                slow_skill, slow_meta, meta_guidance = run_skillopt_slow_update(
                    step_idx=r,
                    previous_epoch_skill_md=prev_epoch_skill,
                    current_skill_md=best_skill,
                    previous_epoch_evidences=prev_epoch_evidences,
                    current_epoch_evidences=current_evidences,
                    meta_guidance=meta_guidance,
                    llm=llm,
                    out_dir=out_dir,
                    all_task_slugs=all_task_slugs,
                )
                if slow_meta.get("slow_changed"):
                    slow_tar = package_agent_state_tar(
                        slow_skill,
                        base_agents_md,
                        states_dir / f"state_{slow_version}_candidate.tar.gz",
                    )
                    print(f"=== [SKILLOPT × {args.harness} · Level {args.level}] Step {r} (Slow/Meta): Evaluating {slow_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
                    slow_trials = run_harbor_trials_batch(
                        tasks=args.train_tasks,
                        gpu_ids=gpu_ids,
                        harbor_bin=args.harbor_bin,
                        data_repo_dir=data_repo_dir,
                        split_name=train_split_label,
                        harness=args.harness,
                        model_name=args.model,
                        thinking=args.thinking,
                        penguin_version=args.penguin_version,
                        run_timeout=args.run_timeout,
                        max_turns=args.max_turns,
                        agent_state_tar=slow_tar,
                        jobs_dir=jobs_dir,
                        job_prefix=f"step{r}_slow_train",
                    )
                    slow_agg = aggregate_measurements(slow_trials)
                    slow_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in slow_trials]
                    slow_accepted = slow_agg["mean_reward"] > best_train_agg["mean_reward"]
                    if slow_accepted:
                        best_train_agg = slow_agg
                        best_trials = slow_trials
                        best_skill = slow_skill
                        best_tar = slow_tar
                        best_version = slow_version
                        current_evidences = slow_evidences
                    else:
                        rejected_buffer.append(
                            {
                                "step": r,
                                "candidate_version": slow_version,
                                "candidate_mean_reward": slow_agg["mean_reward"],
                                "incumbent_mean_reward": best_train_agg["mean_reward"],
                                "step_meta": slow_meta,
                            }
                        )
                    steps_history.append(
                        {
                            "step": r,
                            "version": slow_version,
                            "measurement_role": "slow_comparison",
                            "curve_kind": "benchmark_score",
                            "accepted": slow_accepted,
                            "retained_version": best_version,
                            "method_state": slow_meta,
                            "train_metrics": slow_agg,
                        }
                    )
            prev_epoch_skill = epoch_start_skill
            prev_epoch_evidences = epoch_start_evidences

    # -----------------------------------------------------------------------
    # Method 2: Official SkillAdam (`@penguinharness/skilladam-rsi-toolkit`)
    # -----------------------------------------------------------------------
    elif args.method == "skilladam":
        print(f"=== [SKILLADAM × {args.harness} · Level {args.level}] Stage 0: No-Skill Rollout on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        stage0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=None,
            jobs_dir=jobs_dir,
            job_prefix="stage0_noskill",
        )
        stage0_agg = aggregate_measurements(stage0_trials)
        stage0_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in stage0_trials]

        # Initialize Skill (v0) from Stage-0 trajectories & feedback
        init_skill = run_skilladam_initialize(
            stage0_evidences=stage0_evidences,
            llm=llm,
            out_dir=out_dir,
            all_task_slugs=all_task_slugs,
        )
        v0_tar = package_agent_state_tar(init_skill, base_agents_md, states_dir / "state_v0_initial_skill.tar.gz")

        print(f"=== [SKILLADAM × {args.harness} · Level {args.level}] Step 0 (v0): Evaluating Initial Skill on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        v0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=v0_tar,
            jobs_dir=jobs_dir,
            job_prefix="step0_v0_train",
        )
        v0_agg = aggregate_measurements(v0_trials)
        v0_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in v0_trials]

        best_train_agg = v0_agg
        best_trials = v0_trials
        best_skill = init_skill
        best_tar = v0_tar
        best_version = "v0"
        current_evidences = v0_evidences

        steps_history.append(
            {
                "step": 0,
                "version": "no-skill",
                "curve_kind": "benchmark_score",
                "accepted": False,
                "method_state": {"stage": "stage0_no_skill"},
                "train_metrics": stage0_agg,
            }
        )
        steps_history.append(
            {
                "step": 0,
                "version": "v0",
                "curve_kind": "benchmark_score",
                "accepted": True,
                "retained_version": "v0",
                "method_state": {
                    "stage": "initial_skill_evaluation",
                    "init_gain_over_noskill": round(v0_agg["mean_score_100"] - stage0_agg["mean_score_100"], 2),
                },
                "train_metrics": v0_agg,
            }
        )

        eit_issues: list[dict[str, Any]] = []
        v_ema = 0.0
        edit_budget = 4

        for r in range(1, args.rounds + 1):
            cand_version = f"v{r}"
            cand_skill, proposal_info = run_skilladam_propose(
                iteration=r,
                current_skill_md=best_skill,
                rollout_evidences=current_evidences,
                eit_issues=eit_issues,
                edit_budget=edit_budget,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )
            if proposal_info.get("is_null_or_empty") or proposal_info.get("budget_exceeded"):
                # Algorithm 1 null/invalid candidate branch: leave Skill, EIT, V, and budget unchanged
                steps_history.append(
                    {
                        "step": r,
                        "version": cand_version,
                        "curve_kind": "benchmark_score",
                        "accepted": False,
                        "retained_version": best_version,
                        "method_state": {
                            "null_or_invalid_candidate": True,
                            "is_null_or_empty": bool(proposal_info.get("is_null_or_empty")),
                            "budget_exceeded": bool(proposal_info.get("budget_exceeded")),
                            "hunk_count": proposal_info.get("hunk_count", 0),
                            "edit_budget_used": edit_budget,
                            "ema_variance_V": v_ema,
                            "next_adaptive_budget": edit_budget,
                            "eit_issue_count": len(eit_issues),
                        },
                        "train_metrics": best_train_agg,
                    }
                )
                continue
            cand_tar = package_agent_state_tar(cand_skill, base_agents_md, states_dir / f"state_{cand_version}_candidate.tar.gz")

            print(f"=== [SKILLADAM × {args.harness} · Level {args.level}] Step {r}: Evaluating Candidate {cand_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            cand_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=cand_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step{r}_train",
            )
            cand_agg = aggregate_measurements(cand_trials)
            cand_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in cand_trials]

            deltas = [c.reward - b.reward for c, b in zip(cand_trials, best_trials)]
            batch_var, v_ema, next_budget = skilladam_variance_and_budget(deltas, v_ema)
            accepted = cand_agg["mean_reward"] > best_train_agg["mean_reward"]

            eit_issues = run_skilladam_update_eit(
                iteration=r,
                previous_eit=eit_issues,
                current_evidences=current_evidences,
                candidate_evidences=cand_evidences,
                proposal_info=proposal_info,
                accepted=accepted,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )

            method_meta = {
                "edit_budget_used": edit_budget,
                "hunk_count": proposal_info.get("hunk_count", 0),
                "batch_variance": batch_var,
                "ema_variance_V": v_ema,
                "next_adaptive_budget": next_budget,
                "eit_issue_count": len(eit_issues),
                "targeted_issues": proposal_info.get("targeted_issues") or [],
            }
            edit_budget = next_budget

            if accepted:
                best_train_agg = cand_agg
                best_trials = cand_trials
                best_skill = cand_skill
                best_tar = cand_tar
                best_version = cand_version
                current_evidences = cand_evidences

            steps_history.append(
                {
                    "step": r,
                    "version": cand_version,
                    "curve_kind": "benchmark_score",
                    "accepted": accepted,
                    "retained_version": best_version,
                    "method_state": method_meta,
                    "train_metrics": cand_agg,
                }
            )

    # -----------------------------------------------------------------------
    # Method 3: Official RRSI (`@penguinharness/rrsi-rsi-toolkit`)
    # -----------------------------------------------------------------------
    elif args.method == "rrsi":
        incumbent_files = build_rrsi_h0_files()
        v0_tar = package_multi_file_state_tar(incumbent_files, states_dir / "state_v0_H0.tar.gz")

        print(f"=== [RRSI × {args.harness} · Level {args.level}] Step 0: Evaluating H_0 on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        train_v0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=v0_tar,
            jobs_dir=jobs_dir,
            job_prefix="step0_train",
        )
        best_train_agg = aggregate_measurements(train_v0_trials)
        best_trials = train_v0_trials
        best_skill = incumbent_files["skills/rrsi-harness/SKILL.md"]
        best_tar = v0_tar
        best_version = "v0"
        incumbent_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in train_v0_trials]

        calib_matrices: list[list[float]] = [[t.reward for t in train_v0_trials]]
        for calib_idx in range(2, max(1, args.calibration_runs) + 1):
            print(f"=== [RRSI × {args.harness} · Level {args.level}] Step 0 (Calibration {calib_idx}/{args.calibration_runs}): Evaluating H_0 on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            calib_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=v0_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step0_calib_{calib_idx}",
            )
            calib_matrices.append([t.reward for t in calib_trials])

        calib = rrsi_calibrate_noise_band(calib_matrices)
        delta = float(calib["delta"])
        s_incumbent = float(best_train_agg["mean_reward"])
        c_incumbent = float(best_train_agg["total_input_tokens"] + best_train_agg["total_output_tokens"]) / max(len(train_v0_trials), 1)
        s_star = s_incumbent
        s_history = [s_incumbent]
        history_rows: list[dict[str, Any]] = []
        attribution_rows: list[dict[str, Any]] = []
        accepted_structural_components: set[str] = set()

        steps_history.append(
            {
                "step": 0,
                "version": "v0",
                "curve_kind": "benchmark_score",
                "accepted": True,
                "method_state": {"stage": "H0_and_noise_calibration", "calibration": calib},
                "train_metrics": best_train_agg,
            }
        )

        for r in range(1, args.rounds + 1):
            cand_version = f"v{r}"
            cand_files, round_info = run_rrsi_round_propose_and_screen(
                round_t=r - 1,
                total_rounds=args.rounds,
                incumbent_files=incumbent_files,
                incumbent_evidences=incumbent_evidences,
                history_rows=history_rows,
                attribution_rows=attribution_rows,
                s_history=s_history,
                delta=delta,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )

            if cand_files is None:
                # Critic rejected after repairs: skip measurement
                for ed in round_info.get("edits") or []:
                    history_rows.append(
                        {
                            "t": r - 1,
                            "component": ed.get("component"),
                            "outcome": "critic_reject",
                            "delta_S": None,
                            "delta_C": None,
                        }
                    )
                s_history.append(s_incumbent)
                steps_history.append(
                    {
                        "step": r,
                        "version": cand_version,
                        "curve_kind": "benchmark_score",
                        "accepted": False,
                        "retained_version": best_version,
                        "method_state": round_info,
                        "train_metrics": best_train_agg,
                    }
                )
                continue

            cand_tar = package_multi_file_state_tar(cand_files, states_dir / f"state_{cand_version}_candidate.tar.gz")
            print(f"=== [RRSI × {args.harness} · Level {args.level}] Step {r}: Evaluating Screened Candidate {cand_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            cand_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=cand_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step{r}_train",
            )
            cand_agg = aggregate_measurements(cand_trials)
            cand_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in cand_trials]

            s_cand = float(cand_agg["mean_reward"])
            c_cand = float(cand_agg["total_input_tokens"] + cand_agg["total_output_tokens"]) / max(len(cand_trials), 1)
            novelty = len(
                {
                    ed.get("component")
                    for ed in (round_info.get("edits") or [])
                    if ed.get("component") in RRSI_STRUCTURAL_COMPONENTS
                    and ed.get("component") not in accepted_structural_components
                }
            )

            sel = rrsi_algorithm2_select(
                s_cand=s_cand,
                c_cand=c_cand,
                s_incumbent=s_incumbent,
                c_incumbent=c_incumbent,
                s_star=s_star,
                delta=delta,
                novelty=novelty,
            )
            accepted = bool(sel["admissible"])
            outcome_label = "accepted" if accepted else "rejected"
            for ed in round_info.get("edits") or []:
                row = {
                    "t": r - 1,
                    "edit_id": ed.get("id") or f"C{r}",
                    "component": ed.get("component"),
                    "hypothesis": ed.get("hypothesis") or "",
                    "outcome": outcome_label,
                    "delta_S": sel["delta_S"],
                    "delta_C": sel["delta_C"],
                }
                history_rows.append(row)
                attribution_rows.append(row)

            if accepted:
                for ed in round_info.get("edits") or []:
                    comp = ed.get("component")
                    if comp in RRSI_STRUCTURAL_COMPONENTS:
                        accepted_structural_components.add(str(comp))
                incumbent_files = cand_files
                incumbent_evidences = cand_evidences
                s_incumbent = s_cand
                c_incumbent = c_cand
                s_star = max(s_star, s_cand)
                best_train_agg = cand_agg
                best_trials = cand_trials
                best_skill = cand_files["skills/rrsi-harness/SKILL.md"]
                best_tar = cand_tar
                best_version = cand_version

            s_history.append(s_incumbent)
            steps_history.append(
                {
                    "step": r,
                    "version": cand_version,
                    "curve_kind": "benchmark_score",
                    "accepted": accepted,
                    "retained_version": best_version,
                    "method_state": {
                        "directives": round_info["directives"],
                        "critic": round_info["critic"],
                        "edits": round_info["edits"],
                        "selection": sel,
                    },
                    "train_metrics": cand_agg,
                }
            )

    # Freeze best state
    frozen_tar = out_dir / "frozen_agent_state.tar.gz"
    shutil.copyfile(best_tar, frozen_tar)
    frozen_sha256 = file_sha256(frozen_tar)
    frozen_metadata = {
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": best_version,
        "agent_state_tar": str(frozen_tar),
        "agent_state_sha256": frozen_sha256,
        "selection_data": "train_only",
        "final_test_attempts_use_same_state": True,
    }
    # Persist the selection and complete state hash BEFORE observing any held-out result.
    resolved_run["frozen_state"] = frozen_metadata
    resolved_path.write_text(json.dumps(resolved_run, indent=2) + "\n", encoding="utf-8")
    (out_dir / "frozen_state.json").write_text(json.dumps(frozen_metadata, indent=2) + "\n", encoding="utf-8")

    def check_frozen_state() -> None:
        if file_sha256(frozen_tar) != frozen_sha256:
            raise RuntimeError("Frozen agent state changed after train selection; held-out evaluation cannot continue")

    # Held-out Test Comparison (Baseline vs. Final Frozen State)
    baseline_test_agg: dict[str, Any] = {}
    final_test_agg: dict[str, Any] = {}
    final_test_attempts: list[list[TrialMeasurement]] = []
    if args.test_tasks:
        print(f"=== [{args.method.upper()} × {args.harness} · Level {args.level}] Evaluating Baseline vs. Final ({best_version}) on {test_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        base_test_tar = v0_tar if args.method in ("skillopt", "rrsi") else None
        base_test_trials = run_harbor_trials_batch(
            tasks=args.test_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=test_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=base_test_tar,
            jobs_dir=jobs_dir,
            job_prefix="test_baseline",
        )
        n_test_attempts = max(1, int(args.test_attempts))
        for att_idx in range(1, n_test_attempts + 1):
            check_frozen_state()
            att_prefix = "test_final" if att_idx == 1 else f"test_final_attempt{att_idx}"
            att_trials = run_harbor_trials_batch(
                tasks=args.test_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=test_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=frozen_tar,
                jobs_dir=jobs_dir,
                job_prefix=att_prefix,
            )
            check_frozen_state()
            final_test_attempts.append(att_trials)
        baseline_test_agg = aggregate_measurements(base_test_trials)
        final_test_agg = aggregate_measurements(final_test_attempts[0])

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hardware_summary = detect_gpu_hardware_summary(
        gpu_ids,
        (final_test_attempts[0] if final_test_attempts else []) + best_trials,
    )
    train_bench_id = f"penguinharness-benchmark-kernelbench-{train_split_label}"
    test_bench_id = f"penguinharness-benchmark-kernelbench-{test_split_label}" if args.test_tasks else train_bench_id
    rfc_export_root = Path(args.export_rfc0002_dir).resolve() if args.export_rfc0002_dir else (out_dir / "rfc0002")
    default_exp_id = args.experiment_id or f"kernelbench-l{args.level}-{args.method}-{args.harness}-{now_utc[:10]}"
    rfc_exp_dir = export_rfc0002_bundle(
        export_root=rfc_export_root,
        experiment_id=default_exp_id,
        method=args.method,
        harness=args.harness,
        penguin_version=args.penguin_version,
        model_arg=args.model,
        thinking=args.thinking,
        max_turns=args.max_turns,
        run_timeout=args.run_timeout,
        regime=args.regime,
        split_mode=args.split_mode,
        train_benchmark_id=train_bench_id,
        test_benchmark_id=test_bench_id,
        steps_history=steps_history,
        test_attempts_trials=final_test_attempts if final_test_attempts else ([best_trials] if best_trials else []),
        now_utc=now_utc,
        run_metadata={
            "joint_levels": resolved_run["joint_levels"],
            "benchmark_registration": resolved_run["benchmark_registration"],
            "provenance": provenance,
            "frozen_state": frozen_metadata,
            "prepare_workers": args.prepare_workers,
            "scheduling": resolved_run["scheduling"],
            "timing_semantics": resolved_run["timing_semantics"],
        },
    )

    report = {
        "schema": "penguinharness-kernelbench-rsi-report/v2",
        "started_at_utc": exp_started_utc,
        "timestamp_utc": now_utc,
        "total_experiment_wall_seconds": round(time.time() - exp_started_t0, 2),
        "method": args.method,
        "harness": args.harness,
        "agent_import_path": HARNESS_IMPORT_PATHS[args.harness],
        "model": args.model,
        "level": args.level,
        "regime": args.regime,
        "split_mode": args.split_mode,
        "joint_levels": resolved_run["joint_levels"],
        "benchmark_registration": resolved_run["benchmark_registration"],
        "provenance": provenance,
        "resolved_run": str(resolved_path),
        "budget": resolved_run["budget"],
        "train_benchmark_id": train_bench_id,
        "test_benchmark_id": test_bench_id,
        "rfc0002_export_dir": str(rfc_exp_dir),
        "gpus": gpu_ids,
        "prepare_workers": args.prepare_workers,
        "scheduling": resolved_run["scheduling"],
        "schedule_control_file": resolved_run["schedule_control_file"],
        "timing_semantics": resolved_run["timing_semantics"],
        "hardware": hardware_summary,
        "frozen_version": best_version,
        "frozen_agent_state_tar": str(frozen_tar),
        "frozen_agent_state_sha256": frozen_sha256,
        "frozen_state": frozen_metadata,
        "frozen_skill_sha256": hashlib.sha256(best_skill.encode("utf-8")).hexdigest(),
        "optimizer_llm_usage": {
            "calls": llm.calls,
            "input_tokens": llm.total_input_tokens,
            "output_tokens": llm.total_output_tokens,
        },
        "train_tasks": args.train_tasks,
        "test_tasks": args.test_tasks,
        "steps": steps_history,
        "baseline": baseline_test_agg or steps_history[0]["train_metrics"],
        "final": final_test_agg or best_train_agg,
        "final_minus_baseline": round(
            (final_test_agg.get("mean_score_100", best_train_agg["mean_score_100"]))
            - (baseline_test_agg.get("mean_score_100", steps_history[0]["train_metrics"]["mean_score_100"])),
            2,
        ),
    }

    report_path = out_dir / "experiment_report.json"
    report_json = json.dumps(report, indent=2).replace(str(Path.home()), "$HOME") + "\n"
    report_path.write_text(report_json, encoding="utf-8")

    summary_md = f"""# KernelBench RSI Experiment Report: `{args.method.upper()}` × `{args.harness}`

- **RSI Method**: `{args.method}`
- **Target Harness**: `{args.harness}` (`{HARNESS_IMPORT_PATHS[args.harness]}`)
- **Model**: `{args.model}`
- **Protocol**: `level={args.level}`, `{args.regime}`, `{resolved_run['benchmark_registration']}`
- **Train / Test Tasks**: `{len(args.train_tasks)}` / `{len(args.test_tasks)}`
- **Provenance**: `{json.dumps(provenance, sort_keys=True)}`
- **Hardware**: `{hardware_summary}` (GPUs: `{','.join(gpu_ids)}`)
- **Experiment Window**: `{exp_started_utc}` $\rightarrow$ `{now_utc}` (`{round(time.time() - exp_started_t0, 2)}s`)
- **RFC-0002 Export**: `{rfc_exp_dir}`
- **Frozen Version**: `{best_version}` (`{frozen_tar}`)
- **Frozen State SHA-256**: `{frozen_sha256}` (same state for every final test attempt)
- **Optimizer LLM Calls**: `{llm.calls}` (`{llm.total_input_tokens}` in / `{llm.total_output_tokens}` out tokens)
- **Baseline Score (0–100)**: `{report['baseline']['mean_score_100']}`
- **Final Score (0–100)**: `{report['final']['mean_score_100']}`
- **Gain (`final_minus_baseline`)**: `{report['final_minus_baseline']:+.2f}`
"""
    (out_dir / "experiment_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"[Done] Saved RSI report to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
