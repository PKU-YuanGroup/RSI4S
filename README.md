<div align="center">

# RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science

Peking University–YuanKong Intelligence AI Joint Research Laboratory

<p>
  <a href="https://arxiv.org/abs/2612.10785"><img alt="arXiv:2612.10785" src="https://img.shields.io/badge/arXiv-2612.10785-b31b1b.svg"></a>
  <a href="https://modelscope.cn/datasets/purshow/RSI4S-Bench"><img alt="Dataset: ModelScope" src="https://img.shields.io/badge/Dataset-ModelScope-624aff.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-d97706.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3fb950.svg">
  <img alt="48 projects" src="https://img.shields.io/badge/projects-48-58a6ff.svg">
  <img alt="Levels L3/L4/L5" src="https://img.shields.io/badge/levels-L3%20%7C%20L4%20%7C%20L5-bc8cff.svg">
  <img alt="Budget 4 h" src="https://img.shields.io/badge/budget-4%20h%20per%20project-8b949e.svg">
</p>

[arXiv](https://arxiv.org/abs/2612.10785) · [Paper PDF](https://arxiv.org/pdf/2612.10785) · [Dataset](https://modelscope.cn/datasets/purshow/RSI4S-Bench) · [Results](#results-across-eight-models) · [Quick start](#quick-start) · [Citation](#citation) · **English** · [简体中文](README.zh-CN.md)

</div>

---

**Can scientific agents improve the way they do research?** RSI4S-Bench turns 48 published studies across five scientific domains into multi-round research environments where agents acquire data, run experiments, and revise their own research programs under a shared four-hour budget. Across eight language models, agents already adapt their methods to experimental feedback, yet letting the supervisory agent rewrite itself does not consistently improve performance.

<p align="center">
  <a href="docs/figures/teaser.png"><img src="docs/figures/teaser.png" alt="RSI4S-Bench overview: pairwise win shares of eight models across L3, L4, and L5, a protein inverse-folding self-improvement example, and the evaluated autonomous RSI levels" width="1000"/></a>
</p>

*Overview (paper Figure 1). The protein inverse-folding example tracks one chain whose residue recovery rises from 25% to 36% and then 41% as the agent handles missing coordinates and revises its geometric encoding.*

## Results across eight models

### 1. Overall performance, domain win shares, and Meta self-modification

**Research performance.** Gemini-4-Argon leads L3 (83.8%) and L4 (82.9%) overall and tops four of five scientific domains, while Qwen4-Max leads medicine & public health (80.2%) and L5 (86.7%). Percentages are pairwise win shares against the other seven models, with equal weight per project and ties counted as half a win (50% = parity; not raw task accuracy).

| Model | L3 (%) | L4 (%) | L5 (%) | Life sci. (%) | Chemistry (%) | Materials (%) | Env. & energy (%) | Med. & PH (%) | L4 vs L3 (W / T / L) | Meta edits (/48) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Gemini-4-Argon** | **83.8** | **82.9** | 67.3 | **94.2** | **78.0** | **87.1** | **79.6** | 71.4 | 26 / 4 / 18 | 1 |
| **Qwen4-Max** | 66.5 | 67.3 | **86.7** | 61.2 | 59.6 | 77.0 | 67.3 | **80.2** | 26 / 5 / 17 | 38 |
| **MiniMax-M4** | 60.1 | 58.7 | 55.4 | 57.8 | 57.4 | 57.4 | 57.1 | 67.5 | 20 / 3 / 25 | 36 |
| **Deepseek-4.1-Flash** | 47.5 | 47.2 | 51.0 | 45.3 | 44.0 | 57.3 | 59.2 | 40.5 | 24 / 4 / 20 | 18 |
| **Kimi-K3.1-Pro** | 45.3 | 45.5 | 47.7 | 45.3 | 49.0 | 50.2 | 39.8 | 42.9 | 20 / 5 / 23 | 6 |
| **Qwen-3.8-Flash** | 45.8 | 41.0 | 38.2 | 39.7 | 44.8 | 39.6 | 49.0 | 46.0 | 22 / 5 / 21 | 40 |
| **GLM-5.3-Flash** | 35.8 | 37.4 | 24.1 | 37.9 | 35.1 | 25.7 | 39.8 | 39.7 | 22 / 2 / 24 | 26 |
| **Hunyuan-4** | 15.1 | 19.9 | 29.6 | 18.5 | 31.9 | 5.7 | 8.2 | 11.9 | 23 / 2 / 23 | 28 |

*Models are ordered by mean L3/L4 win share; domain columns pool L3 and L4 equally; L5 covers the 7 projects across two transfer chains. Meta edits count L4 runs (out of 48) in which the Meta Agent published at least one revision to itself.*

### 2. Self-modification: L4 versus L3

Across all **384** model–project comparisons (8 models × 48 projects), L4 wins **183**, ties **30**, and loses **171** against L3—a decisive win rate of **51.7%** (183/354; 95% CI 46.4%–57.0%, two-sided sign-test *p* = 0.5588). Models also differ sharply in their tendency to self-modify: **Gemini-4-Argon** edits its Meta Agent on only **1 of 48** projects, whereas **Qwen-3.8-Flash** does so on **40 of 48**. Across all 384 L4 runs, 191 (49.7%) perform no Meta self-modification, and editing more frequently does not yield higher L4-over-L3 win rates.

<details>
<summary><b>Expand: per-project L4 versus L3 outcomes across eight models (Figure D.1)</b></summary>

<br>

<p align="center">
  <a href="docs/figures/results-l3-l4.png"><img src="docs/figures/results-l3-l4.png" alt="Project-level L4 versus L3 outcomes across eight models and five domains" width="1000"/></a>
</p>

</details>

### 3. Fixed-program controls and cross-task transfer (L5)

- **Fixed-Agent control (3 models × 6 projects):** Keeping both Task and Meta programs fixed while still running multi-round experiments beats L3 in **13 of 18** pairs and beats L4 in **15 of 18** ([paper Table 3](https://arxiv.org/pdf/2612.10785#page=8)).
- **Full cross-task transfer (L5):** Under the uniform single-run protocol across two chains (protein and molecule; 5 downstream projects yielding 6 evaluation settings per model), full transfer outperforms fresh L4 runs in **19 of 48** comparisons.
- **Component ablation (frozen downstream Meta):** In a separate controlled study across 3 models and 2 within-domain transfer paths, inheriting evolved task code together with distilled research notes (`Task + Notes`) improves over Fresh in **all 6 of 6** model–path pairs ([paper Table 3b](https://arxiv.org/pdf/2612.10785#page=8)).

<details>
<summary><b>Expand: cross-task transfer Δ = L5 − L4 across eight models (Table E.4)</b></summary>

<br>

Chain starts (`LIFE_13`, `CHEM_02`) have no upstream donor and are omitted. `ADMET` and `DRD2/QED` are two settings of `CHEM_08`. Values are in native units (percentage points for `%` metrics).

| Model | Protein: Interfaces (AUROC ↑) | Protein: Protein–DNA (MAE ↓) | Molecule: ADMET (Success pp ↑) | Molecule: DRD2/QED (SR@0.4 pp ↑) | Molecule: Linker (Validity pp ↑) | Molecule: Pocket (Vina ↓) | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Gemini-4-Argon | −0.004 | +0.010 | −2.77 | −23.13 | +0.16 | +0.03 | 1/6 |
| Qwen4-Max | +0.007 | +0.003 | +8.85 | −2.88 | +2.00 | −0.35 | 4/6 |
| MiniMax-M4 | +0.009 | +0.010 | −10.27 | −2.00 | −11.50 | +0.29 | 1/6 |
| Deepseek-4.1-Flash | +0.008 | +0.014 | −22.93 | −23.25 | +10.08 | −0.23 | 3/6 |
| Kimi-K3.1-Pro | −0.017 | −0.023 | +3.17 | −7.63 | +4.61 | +1.01 | 3/6 |
| Qwen-3.8-Flash | −0.011 | +0.002 | −5.21 | −7.00 | −10.30 | +0.01 | 0/6 |
| GLM-5.3-Flash | +0.009 | +0.025 | +25.50 | +6.50 | −18.85 | +1.35 | 3/6 |
| Hunyuan-4 | +0.002 | +0.011 | +1.63 | −19.37 | +8.12 | −0.07 | 4/6 |
| **Improved** | **5/8** | **1/8** | **4/8** | **1/8** | **5/8** | **3/8** | **19/48** |

</details>

### 4. Scientific validity audits

Primary benchmark scores can diverge sharply from physical or chemical validity. On 3D molecular linker design (`CHEM_07`), supervisory self-modification moves native 2D chemical validity and audited 3D geometric pass rate (PoseBusters) in **opposite directions for 5 of 8 models**. Across six domain-specific scientific checks on four generative/structural tasks, **28 of 48** L4-versus-L3 verdicts change (including transitions involving ties).

<details>
<summary><b>Expand: scientific validity audits and verdict shifts (Table 4)</b></summary>

<br>

**a. 3D molecular linker design (`CHEM_07`, Δ = L4 − L3 in percentage points)**

| Model | 2D validity L3 (%) ↑ | 2D validity L4 (%) ↑ | 2D Δ (pp) | 3D geometry L3 (%) ↑ | 3D geometry L4 (%) ↑ | 3D Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deepseek-4.1-Flash | 91.76 | 83.39 | −8.37 | 0.00 | 58.15 | **+58.15** |
| Qwen-3.8-Flash | 81.31 | 82.13 | +0.82 | 69.03 | 20.67 | **−48.36** |

**b. Six scientific validity checks across eight models**

| Scientific task | Primary metric | Scientific check | Changed L4 vs L3 judgments |
| --- | --- | --- | :---: |
| Targeted generation (`CHEM_04`) | Success rate | Synthesizability + success | 4/8 |
| Molecular linker design (`CHEM_07`) | 2D validity | 3D geometry | 5/8 |
| ADMET optimization (`CHEM_08`) | Success rate | Synthetic complexity | 4/8 |
| DRD2/QED optimization (`CHEM_08`) | Success rate | Synthetic complexity | 6/8 |
| RNA folding (`LIFE_11`) | F1 | Canonical pairing | 4/8 |
| RNA folding (`LIFE_11`) | F1 | Folding energy | 5/8 |

</details>

## Examples: how scientific outputs change across rounds

<p align="center">
  <a href="docs/figures/argon-cases.png"><img src="docs/figures/argon-cases.png" alt="Four Gemini-4-Argon runs on protein sequence design, enzyme optimum pH, molecular linker design, and RNA secondary structure: one validation example per task across Task-program revisions, with full-validation scores shown at top right" width="1000"/></a>
</p>

Each panel tracks one validation example across successive Task-program revisions from Gemini-4-Argon's L3/L4 trajectories (`LIFE_13`, `LIFE_12`, `CHEM_07`, `LIFE_11`); red labels mark Meta edits to the Task program, and top-right values cover the full validation split.

## Evaluation protocol

Each project gives an agent system a scientific objective, authorized data, and a shared **four-hour research budget** (at most 40 Task rounds; base LLM weights stay fixed). Two agents work inside it:

- **Task Agent** reads the task, writes and runs code, trains models, evaluates on validation data, and requests labels.
- **Meta Agent** reviews the history, revises the Task Agent (prompts, tools, control flow), and decides which labels to acquire.

After research, Meta selects one previously validated model; the host freezes it and scores it **once** on the held-out Test set. Test results never reach the agents. `MAT_01` and `CHEM_01` are simulated experiments without a separate Test set; see step 5 for how they are scored.

| Level | What may change | How to run |
| --- | --- | --- |
| **L3** | Meta revises the Task Agent program across rounds; Meta itself stays fixed. | batch runner, mode `fixed` |
| **L4** | Meta can also revise its own rules, prompts, tools, and code. | batch runner, mode `coevolve` |
| **L5** | L4 within each project, plus the evolved Task/Meta programs and distilled research notes carried along a task chain (fresh data per downstream project). | batch runner with `--chain` |

The batch runner pairs L3 + L4 by default for the selected tasks; L5 is run separately.

## Quick start

> **Note on model identifiers:** The paper evaluates eight models. The current public [`rsi/providers.py`](rsi/providers.py) does not yet include direct identifiers for `Qwen4-Max`, `MiniMax-M4`, or `Hunyuan-4`; use one of the supported identifiers below or add your own provider contract.

### Requirements

- **Linux x86_64, run as root.** Agent code runs in a sandbox that drops to a dedicated UID and applies Landlock (ABI ≥ 3) and seccomp (`libseccomp.so.2`).
- **8 NVIDIA GPUs and two CPU sockets with at least 32 physical cores each**; it does not run on less.
- **One Python environment, `rsi4s`** (Python 3.11.16), from [`requirements.txt`](requirements.txt). Every task group, both simulators and the batch runner use it:

  ```bash
  git clone https://github.com/PKU-YuanGroup/RSI4S.git && cd RSI4S
  python3.11 -m venv /envs/rsi4s && /envs/rsi4s/bin/pip install -r requirements.txt
  ```

  The file adds the CUDA 12.1 wheel indexes for `torch`, `torchvision` and `dgl`. `prepare` and the simulators refuse an interpreter whose packages differ from `requirements.txt` in any way, extra packages included, because the environment defines which libraries the agents can use. Install nothing else into it; use another environment for your own tools.
- **A model API.** Supported identifiers (OpenAI-compatible chat completions with streaming):

  | `--model` | Provider |
  | --- | --- |
  | `deepseek-flash` | DeepSeek API |
  | `deepseek-v4.1-flash-1017` | DeepSeek on Alibaba Cloud Bailian |
  | `qwen3.8-flash` | Alibaba Cloud Bailian |
  | `ZHIPU/GLM-5.3-Flash` | Alibaba Cloud Bailian |
  | `mimo-v2.6-pro` | Xiaomi MiMo |
  | `gemini-4-argon` | Google Gemini API (OpenAI-compatible endpoint) or a compatible gateway |
  | `kimi-k3.1-pro` | Moonshot Kimi API |

  The `gemini-4-argon` and `kimi-k3.1-pro` request settings follow the providers' documentation; the reported Gemini results were obtained through an OpenAI-compatible gateway, and neither setting has been checked against the official endpoints.

  Credentials are a JSON file kept outside the repository: `{"api_key": "sk-...", "base_url": "https://.../v1"}` (or `"api_key_file": "key.txt"` instead of `api_key`).

### 1. Download and unpack the data

The dataset is [`purshow/RSI4S-Bench`](https://modelscope.cn/datasets/purshow/RSI4S-Bench) on ModelScope (≈212 GB compressed, 317 GB unpacked). `rsi4s` includes `modelscope`, so the same interpreter downloads the data. If access is restricted, log in first: `/envs/rsi4s/bin/python -c "from modelscope.hub.api import HubApi; HubApi().login('<token>')"`.

```bash
/envs/rsi4s/bin/python - <<'PY'
from modelscope.hub.snapshot_download import dataset_snapshot_download
dataset_snapshot_download(dataset_id="purshow/RSI4S-Bench", local_dir="./task48_download", max_workers=4)
PY
/envs/rsi4s/bin/python task48_download/tools/unpack.py --dest /data/rsi4s   # -> /data/rsi4s/rsi4s_task48/
```

To fetch only some tasks, pass `allow_patterns=["*.md", "*.json", "SHA256SUMS", "files.jsonl.gz", "tools/*", "archives/LIFE_06.tar.gz.part*"]` to `dataset_snapshot_download` and `--tasks LIFE_06` to `unpack.py`. `unpack.py` (Python ≥ 3.10, standard library only) verifies every archive part and every extracted file. The dataset's `TASKS.md` lists all 48 tasks.

### 2. Bind the data to this checkout

In the checkout:

```bash
python tools/setup_data.py --bundle /data/rsi4s/rsi4s_task48 --out /data/rsi4s/bound \
    --credentials /path/to/credentials.json --python /envs/rsi4s/bin/python
```

`setup_data.py` copies no data. It creates `/data/rsi4s/bound` (links into the dataset plus small writable state) and writes your paths and the `rsi4s` interpreter into the six task-group configs under `configs/` (`source /data/rsi4s/bound/env.sh` sets the optional `MEDRSEE_HOME` default). To change paths, run it again with a new `--out`, and prepare new studies with `--fresh-releases`. The dataset contains Test labels (`organizer/`); never expose it to the agents' environment.

### 3. Run L3 and L4

```bash
PY=/envs/rsi4s/bin/python
$PY -m maintenance.task48_prepare prepare --out runs/l3l4-qwen --model qwen3.8-flash --fresh-releases
$PY -m maintenance.task48 launch --out runs/l3l4-qwen
```

`prepare` checks every task group (data, the `rsi4s` environment, simulator sources), freezes code + data + environment into `provenance/releases/<run>/`, builds the ENV_02 Test-input cache when ENV_02 is included (≈3 GB, first time only) and sends one connectivity request to the model. Nothing starts if a check fails. `launch` then runs all **fixed (L3)** jobs, then all **coevolve (L4)** jobs, in waves of 16, and writes the report. A full study is 96 four-hour jobs: run `launch` under `tmux`/`nohup`.

Useful `prepare` options:

| Option | Effect |
| --- | --- |
| `--tasks LIFE_13 MED_02 ...` | run a subset of the 48 tasks |
| `--mode-order coevolve fixed` | run L4 before L3 |
| `--solve-seconds 1800` | shorter research budget (for a trial run, not for reported results) |
| `--credentials FILE` | override the configured credentials |
| `--api-max-retries N` | retries per model request (default 3) |

Run directories must be new and live under `runs/`. A study is never restarted implicitly; a failed job keeps its records and is reported as failed.

### 4. Run L5 (task chains)

```bash
$PY -m maintenance.task48_prepare prepare --out runs/l5-qwen --model qwen3.8-flash --fresh-releases \
    --chain protein=LIFE_13,LIFE_06,LIFE_08 \
    --chain molecule=CHEM_02,CHEM_08,CHEM_07,CHEM_06
$PY -m maintenance.task48 launch --out runs/l5-qwen
```

Each chain runs its tasks in order (chains run in parallel). After a task's final selection and before its Test scoring, Meta has a 30-minute distillation session outside the research budget; the Task/Meta agent sources and `research_experience.md` are sealed and the next task starts from them. Data, labels, history and Test results are never carried over. Compare an L5 task with the same task's L4 run. Options: `--chain-modes coevolve fixed` (also run a fixed-Meta chain), `--chain-distillation-seconds N`.

### 5. Read the results

| Path | Contents |
| --- | --- |
| `runs/<study>/report/summary.md` | study report; `runs.csv`, `metrics.csv`, `comparisons.csv` next to it |
| `runs/<study>/<mode>/<task>/summary.json` | one job: status, selected model, `final_test`, budget use |
| `runs/<study>/<mode>/<task>/` | full trajectory: conversations, agent source versions, evaluations, API usage |
| `runs/<study>/supervisor.json` | scheduler state of every job |
| `runs/<study>/environment.json` | CPU, GPU and kernel of the machine, recorded by `prepare` |

Metrics are each task's native metrics in their native units and directions. `MAT_01` and `CHEM_01` repeat episodes on one fixed scenario and report the best completed episode (`simulator/episodes.json` lists them all); they have no independent Test set.

### Rules

- Research uses Train and Validation only. Labels come from a shared query budget: 10% of the training pool labeled at start, up to another 50% purchasable (exact counts per task in its `problem/` directory). `MAT_01` and `CHEM_01` have no label pool; they spend only the simulator's action allowance.
- The 4-hour budget is one clock shared by all Task and Meta generations; at most 40 Task rounds. Failed model requests are retried and their time is returned to the clock (at most 1 hour per job).
- Test runs once, after Meta's final selection and the freeze, and is never fed back.
- No independent LLM judge is used; records show `judge.status=disabled`.

### Evaluate your own model or agent

- **Model:** add its identifier to `SUPPORTED_MODELS` and a request contract to `_API_CONTRACTS` in [`rsi/providers.py`](rsi/providers.py) (plus `_DOCUMENTED_LIMITS` if its `/models` endpoint does not report `max_output_tokens`). Then pass `--model`.
- **Agent:** the initial agents are [`agent/task/`](agent/task) and [`agent/meta/`](agent/meta) (entry point `step(state, context, response)`, prompts, tools). Keep the host interfaces, task definitions and evaluators unchanged; `prepare` freezes the new sources automatically.

Keep task set, budget, initial agent and hardware identical when comparing models.

### Repository layout

| Path | Contents |
| --- | --- |
| `run_rsi.py` | low-level CLI: `preflight`, `run` (one config group, no chains, no NatureBench Test scoring), `freeze`, `verify` |
| `maintenance/task48_prepare.py`, `maintenance/task48.py` | batch runner: `prepare`, `check`, `launch`, `report` |
| `tools/setup_data.py` | binds the dataset and writes the configs |
| `configs/` | six task-group configs, `task_48.json` (task → group index), task lists |
| `agent/` | initial Task and Meta agents |
| `rsi/` | host: scheduling, API client, budgets, sandbox, history, freeze, chains |
| `benchmarks/` | data access, output checks and scoring: `naturebench_active/`, `medrsee/`, `simulator/` |
| `tasks/` | task instructions shown to the agents: `naturebench-active/`, `medrsee/`, `simulator/`, `resp/` |
| `docs/task_48.md` | all 48 tasks with inputs, outputs and the L5 chains |

## Citation

```bibtex
@misc{ning2026rsi4sbench,
  title = {{RSI4S-Bench}: Benchmarking Recursive Self-Improvement for Science},
  author = {Ning, Munan and Niu, Yuwei and Li, Hao and Yao, Jiayu and Ning, Kunpeng and Cao, Meng and Liu, Yuyang and Zhou, Pan and Tian, Yonghong and Yuan, Li},
  year = {2026},
  eprint = {2612.10785},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.10785}
}
```

## License and acknowledgments

RSI4S-Bench builds on [NatureBench](https://github.com/FrontisAI/NatureBench) and [HyperAgents](https://github.com/facebookresearch/HyperAgents). Code: [LICENSE](LICENSE); files adapted from HyperAgents (marked in their headers) are under [CC BY-NC-SA 4.0](HYPERAGENTS-LICENSE.md). Each task's source data keeps its upstream terms.
