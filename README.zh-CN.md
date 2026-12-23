<div align="center">

# RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science

北京大学—元空 AI 联合实验室

<p>
  <a href="https://arxiv.org/abs/2612.10785"><img alt="arXiv:2612.10785" src="https://img.shields.io/badge/arXiv-2612.10785-b31b1b.svg"></a>
  <a href="https://modelscope.cn/datasets/purshow/RSI4S-Bench"><img alt="Dataset: ModelScope" src="https://img.shields.io/badge/Dataset-ModelScope-624aff.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-d97706.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3fb950.svg">
  <img alt="48 个项目" src="https://img.shields.io/badge/projects-48-58a6ff.svg">
  <img alt="层级 L3/L4/L5" src="https://img.shields.io/badge/levels-L3%20%7C%20L4%20%7C%20L5-bc8cff.svg">
  <img alt="每项目 4 小时" src="https://img.shields.io/badge/budget-4%20h%20per%20project-8b949e.svg">
</p>

[arXiv](https://arxiv.org/abs/2612.10785) · [论文 PDF](https://arxiv.org/pdf/2612.10785) · [数据集](https://modelscope.cn/datasets/purshow/RSI4S-Bench) · [八模型结果](#八模型结果) · [快速开始](#快速开始) · [引用](#引用) · [English](README.md) · **简体中文**

</div>

---

**智能体能通过科研实践改进自己的研究方法吗？** RSI4S-Bench 将五个科学领域的 48 项已发表研究转化为多轮实验环境，让智能体在共享的 4 小时预算内自主获取数据、运行实验并修改自身研究程序。八个模型的结果显示，智能体已经能根据实验反馈调整科研方案，但让负责监督修改的 Meta Agent 也改写自身，并未带来稳定收益。

<p align="center">
  <a href="docs/figures/teaser.png"><img src="docs/figures/teaser.png" alt="RSI4S-Bench 总览：八个模型在 L3、L4、L5 的两两胜分、蛋白质逆折叠自改写案例及评测的自主 RSI 层级" width="1000"/></a>
</p>

*总览（论文 Figure 1）。图中蛋白质逆折叠案例跟踪同一条链：智能体先处理缺失坐标，再修改几何编码，残基恢复率从 25% 提高到 36%，随后达到 41%。*

## 八模型结果

### 1. 总体表现、五领域胜分与 Meta 自修改统计

**研究表现。** Gemini-4-Argon 在 L3（83.8%）和 L4（82.9%）位居第一，并领跑五个领域中的四个；Qwen4-Max 在医学与公共卫生（80.2%）和 L5（86.7%）领先。下表百分比为模型与其余七个模型两两比较的相对胜分，各项目等权、平局计半分（50% 为持平线，非原始任务准确率）。

| 模型 | L3 (%) | L4 (%) | L5 (%) | 生命科学 (%) | 化学 (%) | 材料科学 (%) | 环境与能源 (%) | 医学与公卫 (%) | L4 对 L3（胜/平/负） | Meta 自改项数 (/48) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Gemini-4-Argon** | **83.8** | **82.9** | 67.3 | **94.2** | **78.0** | **87.1** | **79.6** | 71.4 | 26 / 4 / 18 | 1 |
| **Qwen4-Max** | 66.5 | 67.3 | **86.7** | 61.2 | 59.6 | 77.0 | 67.3 | **80.2** | 26 / 5 / 17 | 38 |
| **MiniMax-M4** | 60.1 | 58.7 | 55.4 | 57.8 | 57.4 | 57.4 | 57.1 | 67.5 | 20 / 3 / 25 | 36 |
| **Deepseek-4.1-Flash** | 47.5 | 47.2 | 51.0 | 45.3 | 44.0 | 57.3 | 59.2 | 40.5 | 24 / 4 / 20 | 18 |
| **Kimi-K3.1-Pro** | 45.3 | 45.5 | 47.7 | 45.3 | 49.0 | 50.2 | 39.8 | 42.9 | 20 / 5 / 23 | 6 |
| **Qwen-3.8-Flash** | 45.8 | 41.0 | 38.2 | 39.7 | 44.8 | 39.6 | 49.0 | 46.0 | 22 / 5 / 21 | 40 |
| **GLM-5.3-Flash** | 35.8 | 37.4 | 24.1 | 37.9 | 35.1 | 25.7 | 39.8 | 39.7 | 22 / 2 / 24 | 26 |
| **Hunyuan-4** | 15.1 | 19.9 | 29.6 | 18.5 | 31.9 | 5.7 | 8.2 | 11.9 | 23 / 2 / 23 | 28 |

*模型按 L3 与 L4 平均胜分排序；领域列等权合并 L3 与 L4；L5 覆盖两条迁移链共 7 个项目。最后一列为各模型在 48 项 L4 运行中实际发布过至少一次 Meta 自修改的项目数。*

### 2. 自我修改：L4 对比 L3

在全部 **384** 组模型–项目比较（8 个模型 × 48 项任务）中，L4 相对 L3 为 **183 胜、30 平、171 负**；在分出胜负的 354 组中，L4 胜率为 **51.7%**（95% CI 46.4%–57.0%，双侧符号检验 *p* = 0.5588）。不同模型的自修改倾向差异极大：**Gemini-4-Argon** 仅在 **1/48** 项任务中修改了 Meta Agent，而 **Qwen-3.8-Flash** 在 **40/48** 项任务中进行了修改。384 次 L4 运行中有 191 次（49.7%）从未发生 Meta 自修改，修改更频繁也未带来更高的 L4 胜率。

<details>
<summary><b>展开：八个模型在 48 项任务上 L4 与 L3 的逐项目比较（图 D.1）</b></summary>

<br>

<p align="center">
  <a href="docs/figures/results-l3-l4.png"><img src="docs/figures/results-l3-l4.png" alt="八个模型在五个领域 48 项任务上的 L4 与 L3 逐项目比较" width="1000"/></a>
</p>

</details>

### 3. 固定程序对照与跨任务迁移（L5）

- **固定程序基线（3 模型 × 6 任务）：** 同时固定 Task 与 Meta 程序但保留多轮科研迭代，在 18 组配对中分别有 **13 组**优于 L3、**15 组**优于 L4（见[论文 Table 3](https://arxiv.org/pdf/2612.10785#page=8)）。
- **完整跨任务迁移（L5）：** 在统一单次运行协议下，沿蛋白质与分子两条任务链（5 个下游项目含 6 个评测设置）完整传递程序与笔记，在 **48 组对比中有 19 组**优于从头启动的 L4。
- **迁移组件消融（下游冻结 Meta）：** 在 3 个模型、2 条同领域路径的独立对照中，同时继承演化后的任务代码与蒸馏笔记（`Task + Notes`）在 **6/6** 组组合中均优于从头开始（见[论文 Table 3b](https://arxiv.org/pdf/2612.10785#page=8)）。

<details>
<summary><b>展开：两条任务链的跨任务迁移差值 Δ = L5 − L4（表 E.4）</b></summary>

<br>

链首项目（`LIFE_13`、`CHEM_02`）无上游继承项，不列入表内。`ADMET` 与 `DRD2/QED` 为 `CHEM_08` 的两个设置。数值为各任务原生单位（百分率指标以百分点计）。

| 模型 | 蛋白链：界面预测 (AUROC ↑) | 蛋白链：蛋白–DNA (MAE ↓) | 分子链：ADMET (成功率 pp ↑) | 分子链：DRD2/QED (SR@0.4 pp ↑) | 分子链：连接体 (有效率 pp ↑) | 分子链：口袋生成 (Vina ↓) | 改善数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Gemini-4-Argon | −0.004 | +0.010 | −2.77 | −23.13 | +0.16 | +0.03 | 1/6 |
| Qwen4-Max | +0.007 | +0.003 | +8.85 | −2.88 | +2.00 | −0.35 | 4/6 |
| MiniMax-M4 | +0.009 | +0.010 | −10.27 | −2.00 | −11.50 | +0.29 | 1/6 |
| Deepseek-4.1-Flash | +0.008 | +0.014 | −22.93 | −23.25 | +10.08 | −0.23 | 3/6 |
| Kimi-K3.1-Pro | −0.017 | −0.023 | +3.17 | −7.63 | +4.61 | +1.01 | 3/6 |
| Qwen-3.8-Flash | −0.011 | +0.002 | −5.21 | −7.00 | −10.30 | +0.01 | 0/6 |
| GLM-5.3-Flash | +0.009 | +0.025 | +25.50 | +6.50 | −18.85 | +1.35 | 3/6 |
| Hunyuan-4 | +0.002 | +0.011 | +1.63 | −19.37 | +8.12 | −0.07 | 4/6 |
| **改善数** | **5/8** | **1/8** | **4/8** | **1/8** | **5/8** | **3/8** | **19/48** |

</details>

### 4. 科学有效性审计

主榜原生分数可能与真实物理或化学合理性背离。在三维分子连接体设计（`CHEM_07`）中，允许 Meta 自修改后，**8 个模型里有 5 个**的二维化学有效率与三维几何通过率（PoseBusters）变化方向相反。在四项生成与结构任务的六项科学检查中，**48 组判断有 28 组发生改变**（含涉及平局的变化）。

<details>
<summary><b>展开：科学有效性审计与判断变化统计（表 4）</b></summary>

<br>

**a. 三维分子连接体设计（`CHEM_07`，Δ = L4 − L3，单位：百分点）**

| 模型 | 二维有效率 L3 (%) ↑ | 二维有效率 L4 (%) ↑ | 二维 Δ (pp) | 三维几何通过率 L3 (%) ↑ | 三维几何通过率 L4 (%) ↑ | 三维 Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deepseek-4.1-Flash | 91.76 | 83.39 | −8.37 | 0.00 | 58.15 | **+58.15** |
| Qwen-3.8-Flash | 81.31 | 82.13 | +0.82 | 69.03 | 20.67 | **−48.36** |

**b. 六项科学有效性检查（8 个模型）**

| 科学任务 | 原生主指标 | 科学有效性检查 | L4 与 L3 判断发生变化的模型数 |
| --- | --- | --- | :---: |
| 定向分子生成（`CHEM_04`） | 成功率 | 可合成性 + 成功率 | 4/8 |
| 分子连接体设计（`CHEM_07`） | 二维有效率 | 三维几何合理性 | 5/8 |
| ADMET 优化（`CHEM_08`） | 成功率 | 合成复杂度 | 4/8 |
| DRD2/QED 优化（`CHEM_08`） | 成功率 | 合成复杂度 | 6/8 |
| RNA 折叠（`LIFE_11`） | F1 | 规范配对率 | 4/8 |
| RNA 折叠（`LIFE_11`） | F1 | 折叠自由能 | 5/8 |

</details>

## 案例：科学产物如何随轮次变化

<p align="center">
  <a href="docs/figures/argon-cases.zh-CN.png"><img src="docs/figures/argon-cases.zh-CN.png" alt="Gemini-4-Argon 在四个任务上的案例：蛋白序列设计、酶最适 pH、分子连接体设计、RNA 二级结构。每格跟踪一个验证样本在 Task 程序改写前后的变化，右上角为全验证集指标" width="1000"/></a>
</p>

每格跟踪一个验证样本在 Task 程序修改前后的变化，案例来自 Gemini-4-Argon 的 L3 与 L4 轨迹（`LIFE_13`、`LIFE_12`、`CHEM_07`、`LIFE_11`）；红色标注表示 Meta 对 Task 程序的改动，右上角数字为全验证集指标。

## 评测协议

每个项目给 Agent 系统一个科学目标、授权数据和共享的 **4 小时研究预算**（最多 40 轮 Task 实验，基础语言模型权重保持固定）。系统由两个角色组成：

- **Task Agent**：读取任务说明，写代码、训练模型、在验证集上评估，并提出标签请求。
- **Meta Agent**：回看历史，修改下一代 Task Agent（提示词、工具、控制流程），并决定购买哪些标签。

研究结束后，Meta 在已有验证产物中选定一个模型，宿主冻结后在独立测试集上**只评分一次**。测试集结果不会反馈给 Agent。`MAT_01`、`CHEM_01` 是模拟实验，没有独立测试集，评分方式见第 5 步。

| 层级 | 可修改的内容 | 运行方式 |
| --- | --- | --- |
| **L3** | Meta 可跨轮次修改 Task 程序，Meta 自身保持固定 | 批量运行器，模式 `fixed` |
| **L4** | Meta 还可修改自身的规则、提示词、工具与代码 | 批量运行器，模式 `coevolve` |
| **L5** | 每个项目内同 L4，并沿任务链传递演化后的 Task/Meta 程序与蒸馏笔记（下游项目使用新数据） | 批量运行器加 `--chain` |

批量运行器对所选任务默认成对运行 L3 + L4；L5 单独运行。

## 快速开始

> **关于模型标识的说明：** 论文共评测了八个模型。当前公开的 [`rsi/providers.py`](rsi/providers.py) 尚未列出 `Qwen4-Max`、`MiniMax-M4`、`Hunyuan-4` 的直接运行标识；运行示例请使用下表中的支持标识，或按“评测自己的模型或 Agent”一节自行扩展。

### 运行要求

- **Linux x86_64，以 root 运行。** Agent 代码在沙箱中执行：切换到专用 UID，并启用 Landlock（ABI ≥ 3）与 seccomp（`libseccomp.so.2`）。
- **8 块 NVIDIA GPU，两个 CPU 插槽、每个至少 32 个物理核**，达不到无法运行。
- **一个 Python 环境 `rsi4s`**（Python 3.11.16），按 [`requirements.txt`](requirements.txt) 安装。所有任务组、两个模拟器和批量运行器都用它：

  ```bash
  git clone https://github.com/PKU-YuanGroup/RSI4S.git && cd RSI4S
  python3.11 -m venv /envs/rsi4s && /envs/rsi4s/bin/pip install -r requirements.txt
  ```

  文件里已加上 `torch`、`torchvision`、`dgl` 的 CUDA 12.1 下载源。环境决定了 Agent 能用哪些库，所以只要解释器里的包与 `requirements.txt` 有任何不同（包括多装的包），`prepare` 和模拟器都会拒绝运行。不要往里另装其他包，自己的工具请用别的环境。
- **模型 API。** 支持的模型（OpenAI 兼容、流式的 chat completions）：

  | `--model` | 提供方 |
  | --- | --- |
  | `deepseek-flash` | DeepSeek 官方 API |
  | `deepseek-v4.1-flash-1017` | 阿里云百炼上的 DeepSeek |
  | `qwen3.8-flash` | 阿里云百炼 |
  | `ZHIPU/GLM-5.3-Flash` | 阿里云百炼 |
  | `mimo-v2.6-pro` | 小米 MiMo |
  | `gemini-4-argon` | Google Gemini API（OpenAI 兼容接口）或兼容网关 |
  | `kimi-k3.1-pro` | 月之暗面 Kimi API |

  `gemini-4-argon` 和 `kimi-k3.1-pro` 的请求设置依据各自官方文档；论文中的 Gemini 结果是经 OpenAI 兼容网关得到的，这两个设置都还没有在官方接口上实测。

  凭据是放在仓库外的 JSON 文件：`{"api_key": "sk-...", "base_url": "https://.../v1"}`（也可用 `"api_key_file": "key.txt"` 代替 `api_key`）。

### 1. 下载并解压数据

数据集为 ModelScope 上的 [`purshow/RSI4S-Bench`](https://modelscope.cn/datasets/purshow/RSI4S-Bench)（压缩约 212 GB，解压后 317 GB）。`rsi4s` 已包含 `modelscope`，下载也用同一个解释器。如需登录：`/envs/rsi4s/bin/python -c "from modelscope.hub.api import HubApi; HubApi().login('<token>')"`.

```bash
/envs/rsi4s/bin/python - <<'PY'
from modelscope.hub.snapshot_download import dataset_snapshot_download
dataset_snapshot_download(dataset_id="purshow/RSI4S-Bench", local_dir="./task48_download", max_workers=4)
PY
/envs/rsi4s/bin/python task48_download/tools/unpack.py --dest /data/rsi4s   # 输出 /data/rsi4s/rsi4s_task48/
```

只要部分任务时，给 `dataset_snapshot_download` 加 `allow_patterns=["*.md", "*.json", "SHA256SUMS", "files.jsonl.gz", "tools/*", "archives/LIFE_06.tar.gz.part*"]`，`unpack.py` 加 `--tasks LIFE_06`。`unpack.py` 只用标准库（Python ≥ 3.10），会校验每个分卷和每个解压出的文件。数据集的 `TASKS.md` 列出全部 48 个任务。

### 2. 把数据绑定到代码

在代码目录中运行：

```bash
python tools/setup_data.py --bundle /data/rsi4s/rsi4s_task48 --out /data/rsi4s/bound \
    --credentials /path/to/credentials.json --python /envs/rsi4s/bin/python
```

`setup_data.py` 不复制数据：它建立 `/data/rsi4s/bound`（指向数据集的链接和少量可写状态），并把你的路径和 `rsi4s` 解释器写入 `configs/` 下的六个任务组配置（`source /data/rsi4s/bound/env.sh` 可设置可选的 `MEDRSEE_HOME` 默认值）。路径变化时用新的 `--out` 重新运行，之后的研究用 `--fresh-releases` 准备。数据集含 Test 标签（`organizer/`），不要让 Agent 的环境访问它。

### 3. 运行 L3 和 L4

```bash
PY=/envs/rsi4s/bin/python
$PY -m maintenance.task48_prepare prepare --out runs/l3l4-qwen --model qwen3.8-flash --fresh-releases
$PY -m maintenance.task48 launch --out runs/l3l4-qwen
```

`prepare` 检查每个任务组（数据、`rsi4s` 环境、模拟器源文件），把代码、数据和环境冻结到 `provenance/releases/<运行名>/`；包含 ENV_02 时生成其 Test 输入缓存（约 3 GB，仅首次），并向模型发一次连通性请求。任何检查失败都不会启动。`launch` 先跑完全部 **fixed（L3）**，再跑全部 **coevolve（L4）**，每批 16 个，结束后写报告。完整一次共 96 个 4 小时作业，请在 `tmux`/`nohup` 下运行 `launch`。

常用 `prepare` 参数：

| 参数 | 作用 |
| --- | --- |
| `--tasks LIFE_13 MED_02 ...` | 只跑 48 个任务中的一部分 |
| `--mode-order coevolve fixed` | 先跑 L4 再跑 L3 |
| `--solve-seconds 1800` | 缩短研究预算（用于试跑，不用于报告结果） |
| `--credentials FILE` | 覆盖配置中的凭据 |
| `--api-max-retries N` | 每次模型请求的重试次数（默认 3） |

运行目录必须是 `runs/` 下的新目录。不会隐式重启；失败的作业保留记录并记为失败。

### 4. 运行 L5（任务链）

```bash
$PY -m maintenance.task48_prepare prepare --out runs/l5-qwen --model qwen3.8-flash --fresh-releases \
    --chain protein=LIFE_13,LIFE_06,LIFE_08 \
    --chain molecule=CHEM_02,CHEM_08,CHEM_07,CHEM_06
$PY -m maintenance.task48 launch --out runs/l5-qwen
```

每条链按顺序运行其任务（多条链并行）。每个任务完成最终选模后、Test 评分前，Meta 运行一次 30 分钟的蒸馏（不占研究预算），封存 Task/Meta Agent 源码和 `research_experience.md`，下一个任务从它启动。数据、标签、历史和 Test 结果都不传递。L5 任务应与同一任务的 L4 结果比较。可选：`--chain-modes coevolve fixed`（同时跑固定 Meta 的链）、`--chain-distillation-seconds N`。

### 5. 查看结果

| 位置 | 内容 |
| --- | --- |
| `runs/<研究>/report/summary.md` | 汇总报告；同目录有 `runs.csv`、`metrics.csv`、`comparisons.csv` |
| `runs/<研究>/<模式>/<任务>/summary.json` | 单个作业：状态、选定模型、`final_test`、预算使用 |
| `runs/<研究>/<模式>/<任务>/` | 完整轨迹：对话、Agent 源码版本、评估、API 用量 |
| `runs/<研究>/supervisor.json` | 各作业的调度状态 |
| `runs/<研究>/environment.json` | `prepare` 记录的本机 CPU、GPU 与内核信息 |

指标均为各任务原生指标，保持原单位与方向。`MAT_01`、`CHEM_01` 在同一固定情景上重复 episode，取已完成且主指标有效的最佳 episode（全部记录在 `simulator/episodes.json`），没有独立 Test。

### 评测规则

- 研究期只使用 Train 与 Val。标签来自共享查询预算：开始时标注训练池的 10%，最多再购买 50%（各任务的具体数量见其 `problem/` 目录下的说明）。`MAT_01`、`CHEM_01` 没有标签池，只消耗模拟器的动作配额。
- 4 小时是所有 Task 与 Meta 代际共用的一个时钟，最多 40 轮 Task。模型请求失败会重试，失败耗时退回时钟（每个作业最多 1 小时）。
- Test 只在 Meta 最终选模并冻结后运行一次，结果不回传。
- 不使用独立 LLM Judge，记录为 `judge.status=disabled`。

### 评测自己的模型或 Agent

- **模型：** 在 [`rsi/providers.py`](rsi/providers.py) 的 `SUPPORTED_MODELS` 中加入模型名，在 `_API_CONTRACTS` 中写请求约定（若其 `/models` 不返回 `max_output_tokens`，再加 `_DOCUMENTED_LIMITS`），然后用 `--model` 指定。
- **Agent：** 初始 Agent 在 [`agent/task/`](agent/task) 与 [`agent/meta/`](agent/meta)（入口 `step(state, context, response)`、提示词、工具）。保持宿主接口、任务定义和评估器不变；`prepare` 会自动冻结新的源码。

比较模型时保持任务集、预算、初始 Agent 和硬件一致。

### 目录结构

| 路径 | 内容 |
| --- | --- |
| `run_rsi.py` | 底层命令：`preflight`、`run`（单个配置组，无任务链、无 NatureBench Test 评分）、`freeze`、`verify` |
| `maintenance/task48_prepare.py`、`maintenance/task48.py` | 批量运行器：`prepare`、`check`、`launch`、`report` |
| `tools/setup_data.py` | 绑定数据集并写入配置 |
| `configs/` | 六个任务组配置、`task_48.json`（任务到分组的索引）、任务清单 |
| `agent/` | 初始 Task 与 Meta Agent |
| `rsi/` | 宿主：调度、API 客户端、预算、沙箱、历史、冻结、任务链 |
| `benchmarks/` | 数据授权、输出校验与评分：`naturebench_active/`、`medrsee/`、`simulator/` |
| `tasks/` | 给 Agent 的任务说明：`naturebench-active/`、`medrsee/`、`simulator/`、`resp/` |
| `docs/task_48.md` | 48 个任务的输入、输出及 L5 任务链 |

## 引用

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

## 许可与致谢

RSI4S-Bench 基于 [NatureBench](https://github.com/FrontisAI/NatureBench) 和 [HyperAgents](https://github.com/facebookresearch/HyperAgents) 构建。代码许可见 [LICENSE](LICENSE)；其中改编自 HyperAgents 的文件（文件开头已注明）遵循 [CC BY-NC-SA 4.0](HYPERAGENTS-LICENSE.md)。各任务的源数据遵循其上游许可。
