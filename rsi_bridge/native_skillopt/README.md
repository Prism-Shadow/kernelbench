# Native single-task SkillOpt with uncapped speedup reward

This opt-in runner implements the v7 brokered GPU protocol. The historical v6
pilot in [PILOT.md](PILOT.md) does not establish a strict GPU candidate limit. It leaves the existing RSI entry point and Harbor reward
format unchanged. `native_runner.py` is the entry point; the other modules are
its execution, evidence and recovery helpers.

## Objective and protocol

For a compiled, correct, accepted verifier evaluation, the optimization reward
is `speedup_eager = ref_eager_ms / kernel_ms`, without a cap. A rejected
evaluation scores zero. Missing, inconsistent or non-finite evidence prevents
certification. The original Harbor score is retained as `verifier_reward` and
`verifier_score_100`, separately from `reward_metric=correct_speedup_v1`.

This uses KernelBench's speedup quantity; it does not claim that KernelBench
prescribes this SkillOpt acceptance policy. Selection accepts a candidate Skill
only when its measured reward strictly exceeds the initial Skill's reward.
Thus 6.10 → 6.13 is an improvement even when both legacy verifier rewards are 1.
Ties retain the initial Skill. This single-measurement decision is not a test of
statistical significance.

Each task starts a fresh native optimizer and baseline Skill:

1. Initial: fresh target workspace, baseline Skill, at most 3 submissions.
2. Rollout: another fresh workspace with the same baseline, at most 4 submissions.
3. The native optimizer reads the official SkillOpt toolkit, reflects on the
   measured trajectories and authors a bounded Skill patch.
4. Selection: another fresh workspace with the candidate Skill, at most 3
   submissions. No generated kernel, target conversation or memory is inherited.

An unchanged Skill reuses the initial measurement without a selection invocation.
Failed and duplicate submissions count; unsubmitted drafts do not. Finalization
may retain/restore an admitted measured source, but cannot submit a new candidate.
There is no cross-task learning or state transfer. Without `--tasks`, the runner
uses all 35 tasks in `splits/rep35_no_split.json`, serially on GPU 0.

| Budget | Default |
| --- | --- |
| Target per stage | 8 model requests, 5-minute soft timeout |
| Target lifecycle allowance | 480 additional seconds |
| Outer optimizer per task | 80 requests, 2700 seconds, one SkillOpt update |
| Candidate submissions per task | 3 initial + 4 rollout + 3 selection |
| Harbor setup | Task default multiplied by 2.5 |
| Final verifier | Task's verifier timeout and five correctness seeds |

These are experiment budgets, not the existing runner's per-level defaults.
`fast_p` is the fraction of tasks that are correct and have speedup strictly
greater than p; geometric mean speedup includes positive correct measurements.
Best observed kernel performance and the retained Skill's reward are recorded
separately.

## GPU submission boundary

The solver runs as UID 2001 with dropped capabilities, `no_new_privs`, and an
inherited seccomp filter that denies GPU device ioctls. Its shell, Python
subprocesses, and environment-variable changes cannot directly access CUDA.
A root-owned Unix-socket broker accepts source bytes only, reserves the 3/4/3
quota before evaluation, and stores immutable snapshots and a protected ledger.
The GPU evaluator runs as a different UID (2002), cannot write that ledger or
submit another request, and cannot create Internet sockets. It can use Unix
sockets required by the CUDA runtime. Leftover worker processes are terminated.

Standard candidate-internal autotuning/timing APIs (`triton.autotune`, Triton
benchmark helpers, common Python timers and CUDA Events) are rejected and charged
as failed submissions. The agent is instructed to submit one fixed strategy,
with shape-based dispatch allowed. This is a bound on admitted source evaluations,
not a proof that arbitrary Python/CUDA code contains only one semantic algorithm:
custom hidden tuning can evade an AST screen. Do not describe it as a complete
hostile-code sandbox or a universally proven parameter-search bound.

Each stage starts with a durable empty ledger. A genuine zero-submission stage
scores zero, quarantines any unsubmitted final draft, and performs no free
candidate evaluation. A missing ledger or unfinished evaluation remains an
infrastructure failure. Final verification rechecks the selected admitted source;
normal warmup, correctness trials and timing repeats do not create new candidates.

Requires Linux x86_64 and `libseccomp.so.2` inside the task image. Installation
fails before model calls if the solver GPU-denial preflight fails. Legacy v6
artifacts remain under their original fingerprint and are never reused as v7.

## Prerequisites

Use Linux, Python 3.11+, Docker with NVIDIA GPU support, an idle compatible GPU,
and Harbor 0.23.0. Supply the shared `penguin-harness-benchmark/agents` checkout
with its `penguin_agent` adapter and configured host model credentials. The pilot
used Penguin CLI 0.2.20, SkillOpt toolkit 0.2.19-rc.1 and
`penguin-go/deepseek-flash` with max thinking.

External runtime assets are intentionally not vendored. `--runtime` must contain
`node/bin/node` and
`npm/lib/node_modules/@prismshadow/penguin-cli/dist/penguin.js`.
`--install-bundle` is the offline Penguin Linux x64 bundle for the target;
`--toolkit-tar` is the official package archive and `--toolkit-dir` its extracted
package directory. These assets and the adapter tree are fingerprinted.

Build the repository's verifier image, then apply the narrowly scoped static
checker fix (actual Python `pass` statements are still rejected; inert docstring
text is not). Run from the repository root:

```sh
docker build -t kernelbench-harbor:native-base -f docker/Dockerfile.kernelbench-cuda .
docker build --build-arg BASE_IMAGE=kernelbench-harbor:native-base \
  -t kernelbench-harbor:cuda12.4-a100 \
  -f rsi_bridge/native_skillopt/verifier-image.Dockerfile .
```

The tag must match the base image used by the canonical task Dockerfiles.
The runner checks the installed checker's hash before execution. The patched
checker is derived from ScalingIntelligence/KernelBench at
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1` and retains its MIT license, reproduced
in the repository's `THIRD_PARTY_NOTICES.md`.

## Run and recover

Set the following variables to absolute paths in your environment. The command
without `--execute` performs local/GPU-environment validation and writes a plan;
it makes no model calls or kernel evaluations.

```sh
python3 rsi_bridge/native_skillopt/native_runner.py \
  --runtime "$PENGUIN_RUNTIME" \
  --adapter-dir "$PENGUIN_ADAPTER_DIR" \
  --install-bundle "$PENGUIN_BUNDLE" \
  --toolkit-tar "$SKILLOPT_ARCHIVE" \
  --toolkit-dir "$SKILLOPT_PACKAGE" \
  --tasks level1-001-square-matrix-multiplication level1-003-batched-matrix-multiplication
```

Add `--execute` for the paid two-task pilot. Omit `--tasks` for the 35-task batch.
The default data repository and helper paths resolve from this checkout, and
outputs go under `jobs/native-skillopt-v7/<protocol-fingerprint>/`. Use
`--host-config-root` if the credentials are not in `~/.penguin/data`.

Reissuing the same command reuses only fully certified, hash-matching results.
An incomplete task stops the batch and retains its evidence; it is not silently
rerun with a fresh budget. `--resume` continues an eligible interrupted native
session using only its remaining original budget. For a completed scientific
evaluation with a controller-export failure, use:

```sh
python3 rsi_bridge/native_skillopt/recertify_episode.py --episode "$EPISODE_DIR"
```

Recertification revalidates evidence and seals controller-owned exports with
zero model calls and zero GPU evaluations. It rejects missing/changed evidence.
The patch-command parser recognizes only constrained POSIX backslash-newline
continuations, while rejecting shell chaining, expansion and ordinary newlines.
Do not edit deployed code during a running episode: code, configuration, GPU,
image, toolkit and source identities participate in the protocol fingerprint.
Do not publish runtime directories: they contain private model configuration and
agent traces. The pilot report contains only selected metrics and provenance.

## Tests

```sh
python3 -B -m unittest discover -s rsi_bridge/native_skillopt -p 'test_*.py'
python3 -B -m unittest discover -s tests -p 'test_official_rsi_methods.py'
```

The frozen `target_execution.py` retains the tested Harbor helper's source and
compatibility definitions. The native bridge invokes only `run_harbor_trial`,
forces serial execution and overrides the Penguin adapter with
`strict_native_agent:StrictNativeAgent`. It does not use the helper's
standalone multi-harness CLI. `--legacy-runner-dir` defaults to this repository's
`rsi_bridge` for shared imports and provenance.
