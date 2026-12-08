# STATOR
**STATOR: Copy-Free State Sharing and Live Forking for Isolated GPU Processes on Unified Memory Architectures (Submitted OSDI'27)**

## Introduction
STATOR is a state management framework for copy-free and write-isolated state sharing across isolated inference processes on unified memory architectures (UMAs) with host-page-table GPU access, without kernel or driver changes.
Its key idea is to decouple write ownership from physical allocation and manage GPU access through host page tables.
By allocating context state in shareable memory from creation, STATOR changes write ownership at page granularity without copying completed pages.
To avoid demand paging, STATOR pre-populates and preserves read-only page-table entries with accessed flags set.
Together, these mechanisms enable fault-free GPU reads of one protected physical copy and reduce the parent pause at a fork through in-place publication.

STATOR manages model state through three extent-based techniques:
- **Immutable state extents** store model weights and shared context once for all agents, while private extents isolate per-agent state.
- **Live state fork** allows a running parent to convert completed whole pages into an immutable extent in place while keeping appends private.
- **Extent chains** extend live state forks to agent trees by composing ancestor extents, storing each published segment once.

STATOR is implemented in llama.cpp and PyTorch, and as a plugin for vLLM.

## Key Features
- In-place weights map the model file read-only in every process, and the GPU reads the weights from the mapped pages without a copy in device memory.
- KV cache extents hold the rows of a published prefix in one cache file that every process maps read-only, and each process writes its own rows into a private extent.
- Attach with a CPU populate prepares the page table entries of both extents before the first GPU access, and the GPU reads the shared pages without faults.
- An in-place publish changes the protection of the whole pages of the written rows to read-only without a copy of any row.
- A live state fork allows the Producer to generate after its published rows while its Consumers attach to the published extent.
- Extent chains publish only the rows that each level of an agent tree appends to the extents of its ancestors.
- A PyTorch runtime shares the weights and the state rows of a video generation model and a vision-language-action model through the same extents.
- Drivers for a vision-language model and an audio model publish the rows of images or speech that a parent computed and fork children from them.
- A vLLM plugin shares the weights and the KV cache blocks of a finished request among vLLM server processes.

## Core Components
- `patches/*.patch` — Changes of STATOR to llama.cpp at commit `6f767fe96`, with one complete patch for each engine configuration of the evaluation.
- `drivers/publisher.cpp` / `drivers/publisher_tasks.cpp` — Producer, which computes a prefix, publishes the prefix, and starts the Consumers that attach to the published extent.
- `drivers/prefix_agent.cpp` / `drivers/prefix_agent_private_weights.cpp` — Consumer process, which attaches to a published prefix and generates a continuation, and the variant of the Consumer with the weights in device memory for STATOR (KV).
- `drivers/tree_agent.cpp` — Root, leader, or leaf of an agent tree, which runs a list of steps on one context and publishes on an extent chain.
- `drivers/session_agent.cpp` — Agent session with attach, decode, generation, tool wait, and resume steps, which a runner releases one at a time.
- `drivers/batch_server.cpp` — Batching process, which continues one prefix with several sequences in one batch.
- `drivers/fault_inject.cu` — Preloaded library, which raises one fatal GPU error in the process that loads the library.
- `drivers/timed/` — Drivers with timing points, and Producers for repeated forks, a defective sharer, prompts with a private part, NvSciBuf objects, and agents that are evicted and restored.
- `drivers/timed/media_*.cpp` — Producer and Consumers of a vision-language or audio model, which compute the rows of images or speech, publish them, and fork Consumers while the Producer continues.
- `torch/stator_torch*.py` — PyTorch runtime, which holds the state rows of a model in private and immutable extents, with the variants for repeated forks, layouts, and the Linux baselines.
- `torch/video_*.py` / `torch/vla_*.py` — Publish and attach, live state fork, and agent tree programs of a video generation model (Self-Forcing on Wan2.1 1.3B) and a vision-language-action model (Alpamayo-R1-10B).
- `torch/state_bench*.py` — State sharing between processes with the layouts of the models and without model execution.
- `probes/*.cu` — Measurement programs for the sharing mechanisms of Linux under GPU access: shared, private, and read-only mappings, fork, page cache, page merging, seals, populate requests, address translation reach, and device memory sharing.
- `vllm/stator_vllm/` / `vllm/stator_vllm_direct/` — vLLM plugin with a KV connector, which registers the blocks of a finished request as an immutable extent, and with the direct attachment of the weights.
- `paths.py` — Data root (`STATOR_ROOT`) and the directories of the engines, binaries, models, workloads, and results.

Each engine configuration applies one patch to llama.cpp at commit `6f767fe96`.

| Engine | Patch | Configuration |
|---|---|---|
| `stock` | none | llama.cpp |
| `weights` | `weights_in_place.patch` | in-place weights |
| `kv_only` | `kv_extents_only.patch` | STATOR (KV), whose Consumers read the weights into device memory |
| `extents` | `stator_extents.patch` | immutable and private extents with in-place weights |
| `chains` | `extent_chains.patch` | extent chains |
| `variants` | `stator_variants.patch` | variants of STATOR in Table 4 and the speed of a host-mapped cache |
| `variants_gqa` | `stator_variants_gqa.patch` | attention over grouped query heads on a host-mapped cache |
| `publish` | `stator_publish.patch` | in-place publish, live state fork, and STATOR (Copied File) |
| `publish_repeat` | `stator_repeat_publish.patch` | repeated live state forks |
| `linux` | `linux_baselines.patch` | mappings of the cache file with the sharing mechanisms of Linux |
| `linux_unprotected` | `linux_unprotected.patch` | Shared Map whose publish leaves the published pages writable |
| `nvscibuf` | `stator_nvscibuf.patch` | `publish` with the published rows handed over as NvSciBuf objects through NvSciIpc |

## Installation

### Requirements
- NVIDIA Jetson AGX Thor in the MAXN power mode, with 122.8 GiB of memory shared by the CPU and the GPU and no swap space
- Linux 6.8.12-tegra with the open GPU kernel modules 595.78
- CUDA 13.0, CMake 3.28, GCC with C++20 support, and Python 3.12
- Transparent 2 MiB pages for process memory, and tmpfs with 2 MiB pages for the memory file system
- Passwordless `sudo` for tmpfs mounts, page cache drops, the huge page setting of shared memory, and the reload of `nvidia_uvm`
- vLLM 0.20.0 (cu130), PyTorch 2.10.0, and LMCache 0.5.5 for the batching server (`script_example/00_setup/setup_vllm.sh`)
- A Python environment in `ext/venv-models` with PyTorch 2.11.0, transformers 4.57.1, diffusers 0.31.0, accelerate 1.16.0, hydra-core 1.3.2, einops, and safetensors for the video and vision-language-action models
- NvSciBuf and NvSciIpc (`nvidia-l4t-nvsci`) with two `INTER_PROCESS` endpoints in `/etc/nvsciipc.cfg` for the NvSciBuf runs

### Set Up Environment
```bash
git clone https://github.com/<organization>/STATOR.git
cd STATOR

pip install -r requirements.txt

source setup_env.sh
```

`setup_env.sh` adds `stator_code/` and the experiment directories to `PYTHONPATH`, sets the data root `STATOR_ROOT`, which defaults to the repository root, and sets `STATOR_GPU` to the first GPU that `nvidia-smi` lists.

### Verify Installation
```bash
python3 -c "import paths; print(paths.ROOT)"
python3 script_example/05_agents_over_time/run_traces.py waits_60_120_240
```

The first command prints the data root. The second command checks the session traces of the agent-session experiments against their sha256 values without a GPU run and prints `waits_60_120_240: 18 jobs; traces verified; nothing run`.

## Usage

### Data Layout
STATOR reads the engines, the binaries, the models, and the workloads from the data root and writes one directory per run under `results/`.

| Directory | Content |
|---|---|
| `engines/<engine>/` | llama.cpp at commit `6f767fe96` with the patch of the engine, built in `build/` |
| `bin/`, `bin/timed/` | drivers and probes, with the hashes of each build in `builds.json` |
| `models/` | GGUF model files, the checkpoints of the video and vision-language-action models, and their prepared weights |
| `workloads/` | agent, BFCL, and shared-prefix ratio workloads, and the images, speech, and prompts of the multimodal models in `workloads/media/` |
| `ext/` | vLLM environment, LMCache, the Hugging Face cache, `venv-models`, and the model code of Self-Forcing and Alpamayo |
| `results/` | raw log, metadata, and summary tables of each run |

### Building Engines and Preparing Inputs
```bash
bash script_example/00_setup/build_engines.sh
python3 script_example/00_setup/build_drivers.py
bash script_example/00_setup/prepare_models.sh
bash script_example/00_setup/prepare_workloads.sh
bash script_example/00_setup/setup_vllm.sh
```

`build_engines.sh` clones llama.cpp at commit `6f767fe96`, applies the patch of each engine, and builds the engine in `engines/<engine>/build`. `ENGINES` selects a subset of the engines.
`build_drivers.py` builds the drivers into `bin/` and `bin/timed/`, `libmtmd` of each engine that a multimodal driver links, and the probes into `bin/`, and records the hash of each binary and of its engine library in `builds.json`.
`prepare_models.sh` downloads Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct, Qwen2.5-VL-7B-Instruct, and Voxtral-Mini-3B as GGUF files and checks their sha256 values, downloads Qwen2.5-7B-Instruct-AWQ for vLLM, Self-Forcing with Wan2.1-T2V-1.3B, and Alpamayo-R1-10B, checks out the model code of Self-Forcing (`33593df`) and Alpamayo (`11a0e01`), and writes the weights of the video and vision-language-action models as single safetensors files.
`prepare_workloads.sh` writes the agent workload from the Markdown files of the engine and the tool-calling workloads from BFCL v4 (`simple_python`) at commit `6ea5797` of the gorilla repository.
`setup_vllm.sh` installs vLLM, PyTorch, LMCache, and the plugin of STATOR in `ext/` and checks the sha256 values of the vLLM, PyTorch, and LMCache wheels.

### Reproducing paper results
[script_example/](script_example/) holds one directory per subsection of the evaluation, each with the runners, the summary scripts, and a `run.sh`.
Each runner records the raw log, the metadata of the machine and the binaries, and the summary tables of a run under `results/`.
See [script_example/README.md](script_example/README.md).

## Repository Structure
```
STATOR/
├── stator_code/
│   ├── paths.py
│   ├── patches/
│   │   ├── weights_in_place.patch
│   │   ├── kv_extents_only.patch
│   │   ├── stator_extents.patch
│   │   ├── extent_chains.patch
│   │   ├── stator_variants.patch
│   │   ├── stator_variants_gqa.patch
│   │   ├── stator_publish.patch
│   │   ├── stator_repeat_publish.patch
│   │   ├── linux_baselines.patch
│   │   ├── linux_unprotected.patch
│   │   └── stator_nvscibuf.patch
│   ├── drivers/
│   │   ├── publisher.cpp
│   │   ├── publisher_tasks.cpp
│   │   ├── prefix_agent.cpp
│   │   ├── prefix_agent_private_weights.cpp
│   │   ├── tree_agent.cpp
│   │   ├── session_agent.cpp
│   │   ├── batch_server.cpp
│   │   ├── fault_inject.cu
│   │   └── timed/
│   ├── probes/
│   ├── torch/
│   └── vllm/
│       ├── stator_vllm/
│       ├── stator_vllm_direct/
│       └── diagnostic/
├── script_example/
│   ├── 00_setup/
│   ├── 01_linux_sharing_mechanisms/
│   ├── 02_in_place_extents/
│   ├── 03_hand_over_fork_and_agent_trees/
│   ├── 04_overall_memory_and_capacity/
│   ├── 05_agents_over_time/
│   ├── 06_batching_server/
│   ├── 07_shared_prefix_ratio/
│   ├── 08_multimodal_models/
│   ├── 09_state_level/
│   ├── common/
│   └── README.md
├── requirements.txt
└── setup_env.sh
```
