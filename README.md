# Mpple-Code

Mpple-Code 是一套可运行的代码模型训练流水线，覆盖 **数据生成 → 压缩 → Tokenizer → 从零训练 → LoRA/QLoRA 微调 → 批量评测**。

项目提供两条路线：

1. **从零训练小模型**：用于学习完整流程，可在 CPU 或单卡 GPU 上运行。
2. **基于代码大模型做 LoRA/QLoRA 微调**：推荐路线，使用 Qwen2.5-Coder、StarCoder2 或 CodeLlama，获得实际可用的代码能力。

项目中的身份样本使用 **Mpple AI**。

---

## 特性

- 17 种编程语言的合成代码指令数据生成器
- zstd 流式压缩语料，训练时无需先解压到磁盘
- Byte-level BPE tokenizer 训练与 token 二进制打包
- 从零 GPT 模型训练，支持 CPU / CUDA、梯度累积、断点续训
- Qwen / StarCoder2 / CodeLlama 的 LoRA / QLoRA 微调脚本
- 完整程序型数据生成器：C++ / Python / Java / Go 贪心算法样例
- 可选教程语料抓取脚本，支持限速与断点续抓
- 固定 prompt 批量评测与基座模型对比
- 短周期循环训练与单进程无限训练两种长训模式

---

## 目录结构

```text
Mpple_AI/
├─ requirements.txt              # 从零训练依赖
├─ requirements-finetune.txt     # LoRA/QLoRA 微调依赖
├─ eval_prompts.txt              # 批量评测 prompt
├─ setup_env.bat / .sh           # 基础环境安装
├─ setup_finetune.bat / .sh      # 微调依赖安装
├─ prepare_data.bat / .sh        # 生成并压缩语料
├─ train.bat / .sh               # 从零训练
├─ train_gpu.bat / .sh           # GPU 训练
├─ generate.bat / .sh            # 从零模型生成
├─ finetune.bat / .sh            # LoRA/QLoRA 微调
├─ finetune_generate.bat / .sh   # adapter 单条生成
├─ eval_finetune.sh              # 批量评测
├─ train_forever.sh              # 短周期循环训练
├─ train_infinite.sh             # 单进程无限训练
├─ configs/
│  ├─ model_small.json
│  ├─ model_medium.json
│  ├─ model_gpu_16g.json
│  ├─ model_gpu_24g.json
│  ├─ model_gpu_80g.json
│  ├─ finetune_qwen25_3b_16g.json
│  ├─ finetune_qwen25_7b_24g.json
│  ├─ finetune_starcoder2_7b_24g.json
│  └─ finetune_codellama_7b_24g.json
├─ scripts/
│  ├─ synthesize.py              # 合成多语言代码指令数据
│  ├─ compress_dataset.py        # 压缩为 zstd 分片
│  ├─ generate_full_programs.py  # 生成完整程序型样本
│  ├─ scrape_runoob.py           # 教程语料抓取
│  ├─ train_tokenizer.py
│  ├─ build_dataset.py
│  ├─ train.py
│  ├─ finetune.py
│  ├─ inference_finetune.py
│  └─ eval_finetune.py
└─ data/                         # 运行时生成，已加入 .gitignore
   ├─ raw/synthetic/
   ├─ raw/compressed/
   ├─ raw/full_programs/
   ├─ raw/runoob/
   ├─ tokenizer/
   ├─ processed/
   ├─ checkpoints/
   ├─ adapters/
   └─ eval_results/
```

大型数据与生成物默认不提交到 Git 仓库。

---

## 快速开始

### Linux / macOS

```bash
chmod +x *.sh
./setup_env.sh
./prepare_data.sh --offline

python scripts/train_tokenizer.py --input-dir data/raw/compressed --vocab-size 8192
python scripts/build_dataset.py --input-dir data/raw/compressed

./train.sh --steps 50 --batch-size 4 --block-size 256 --device cpu
./generate.sh --prompt "用 Python 写一个二分查找函数。"
```

### Windows

```bat
setup_env.bat
prepare_data.bat --offline

.venv\Scripts\python.exe scripts\train_tokenizer.py --input-dir data\raw\compressed --vocab-size 8192
.venv\Scripts\python.exe scripts\build_dataset.py --input-dir data\raw\compressed

train.bat --steps 50 --batch-size 4 --block-size 256 --device cpu
generate.bat --prompt "用 Python 写一个二分查找函数。"
```

一键完成数据、tokenizer、训练和示例生成：

```bash
./run_all.sh --compressed-bytes 5GB --raw-bytes 11GB --steps 2000
```

---

## 数据流水线

### 合成数据

默认生成约 11GB 原始 JSONL，并压缩为约 5GB：

```bash
python scripts/synthesize.py --target-bytes 11.5GB --shard-bytes 128MB
python scripts/compress_dataset.py \
  --input-dir data/raw \
  --out-dir data/raw/compressed \
  --target-bytes 5GB \
  --shard-bytes 128MB \
  --level 1 \
  --window-log 12 \
  --reset
```

每条样本格式：

```json
{
  "source": "synthetic",
  "lang": "python",
  "text": "### 指令:\n用 Python 写一个二分查找...\n\n### 回复:\n```python\n...\n```\n<eos>"
}
```

覆盖语言包括 Python、JavaScript、TypeScript、Java、C++、C、C#、Go、Rust、PHP、Ruby、Swift、Kotlin、SQL、Bash、HTML、CSS。

`train_tokenizer.py` 和 `build_dataset.py` 会流式解压 `.jsonl.zst`，不需要手工展开压缩语料。

### 完整程序型数据

短函数模板容易让模型只输出片段。项目提供完整程序数据生成器：

```bash
python scripts/generate_full_programs.py --target-bytes 5GB --shard-bytes 128MB
python scripts/compress_dataset.py \
  --input-dir data/raw/full_programs \
  --out-dir data/raw/compressed \
  --prefix full \
  --target-bytes 2GB \
  --shard-bytes 128MB \
  --reset
```

生成内容包括活动选择、区间合并、分数背包、股票最大利润等完整可编译程序，覆盖 C++ / Python / Java / Go。

### 教程语料（可选）

教程语料抓取脚本遵守目标站点 `robots.txt` 排除项，限速请求，跳过广告与评论区：

```bash
python scripts/scrape_runoob.py \
  --target-bytes 30MB \
  --shard-bytes 8MB \
  --workers 12 \
  --delay 0.1

python scripts/compress_dataset.py \
  --input-dir data/raw/runoob \
  --out-dir data/raw/compressed \
  --prefix runoob \
  --target-bytes 6MB \
  --shard-bytes 4MB \
  --reset
```

抓取状态保存在 `data/raw/runoob/runoob_state.json`，中断后可继续。使用前请确认目标网站条款和原始内容许可。

### Hugging Face 公开数据

```bash
python scripts/download_datasets.py --dry-run
python scripts/download_datasets.py --target-bytes 3GB --sources the-stack-smol,self-oss-instruct
```

部分数据集为 gated dataset，需要先接受 Hugging Face 条款并登录：

```bash
hf auth login
```

下载脚本默认过滤宽松许可证，但仍需自行复核原始数据许可。

---

## 从零训练

默认小模型配置 `configs/model_small.json`。

```text
vocab_size  8192
block_size  512
n_layer     4
n_head      4
n_embd      256
```

GPU 配置：

```bash
python scripts/check_gpu.py
./train_gpu.sh
```

不同显存档位：

```bash
./train_gpu.sh --config configs/model_gpu_16g.json --batch-size 4 --grad-accum 4 --block-size 768 --steps 10000
./train_gpu.sh --config configs/model_gpu_80g.json --batch-size 8 --grad-accum 4 --block-size 1024 --steps 10000
```

训练脚本使用 `numpy.memmap` 读取 token 文件，不会把大数据集一次性载入内存；支持 AdamW、warmup、cosine LR、混合精度、梯度累积和断点续训。

---

## LoRA / QLoRA 微调（推荐）

从零训练的小模型适合学习流程；实际代码能力建议微调已有代码大模型。

| 模型 | HF repo | 许可证 | 格式 |
|---|---|---|---|
| Qwen2.5-Coder-7B-Instruct | `Qwen/Qwen2.5-Coder-7B-Instruct` | Apache-2.0 | chat |
| StarCoder2-7B | `bigcode/starcoder2-7b` | BigCode-OpenRail-M | plain |
| CodeLlama-7B-Instruct | `meta-llama/CodeLlama-7b-Instruct-hf` | Llama 2，gated | chat |

推荐环境：

- Python 3.10+
- PyTorch 2.4+
- CUDA 12.x
- `transformers>=4.44`
- `peft>=0.12`
- `accelerate>=0.34`
- `bitsandbytes>=0.45`

### 快速微调

```bash
chmod +x setup_finetune.sh finetune.sh finetune_generate.sh
./setup_finetune.sh
./finetune.sh
```

默认配置使用 Qwen2.5-Coder-7B、4bit QLoRA、1000 步。

16GB 显存推荐 3B 配置：

```bash
python scripts/finetune.py \
  --config configs/finetune_qwen25_3b_16g.json \
  --steps 300
```

24GB 显存可使用 7B 默认配置。40/80GB 显存可以适当提高 `--max-seq-len`、`--lora-r`，或关闭 4bit 量化。

CodeLlama 需要先接受 Hugging Face 协议并登录。

### 生成测试

```bash
./finetune_generate.sh \
  --adapter-dir data/adapters/qwen25-coder-7b \
  --prompt "用 Go 写一个带超时的 HTTP GET 函数。"
```

---

## 长时训练

### 短周期循环训练

每个 cycle 保存独立 adapter，并从最新 adapter 继续：

```bash
BASE_MODEL=/path/to/Qwen2.5-Coder-3B-Instruct \
CYCLE_STEPS=300 \
./train_forever.sh
```

输出目录：

```text
data/adapters/qwen25-coder-3b-forever/cycle-001-...
data/adapters/qwen25-coder-3b-forever/cycle-002-...
```

从已有 adapter 开始：

```bash
START_ADAPTER=data/adapters/qwen25-coder-3b ./train_forever.sh
```

限制轮数：

```bash
MAX_CYCLES=5 ./train_forever.sh
```

### 单进程无限训练

一个进程持续训练，不重启模型，并定期保存 adapter：

```bash
START_ADAPTER=/path/to/adapter \
BASE_MODEL=/path/to/Qwen2.5-Coder-3B-Instruct \
SAVE_EVERY=200 \
./train_infinite.sh
```

输出：

```text
data/adapters/qwen25-coder-3b-infinite/step-200
data/adapters/qwen25-coder-3b-infinite/step-400
...
```

每轮读取语料时会更换偏移量，避免反复训练同一批样本。按 `Ctrl+C` 会保存当前 adapter 后退出；tmux 中使用 `Ctrl+B` 再按 `D` 只是暂时离开。

注意：长时训练会持续消耗算力，也可能在重复语料上过拟合。建议定期评测并保留不同阶段的 adapter。

---

## 批量评测

`eval_prompts.txt` 包含覆盖 Python/C++/Go/Java、贪心算法、Bug 修复和中文讲解的固定测试题。

微调模型评测：

```bash
./eval_finetune.sh \
  --adapter-dir data/adapters/qwen25-coder-3b \
  --base-model /path/to/Qwen2.5-Coder-3B-Instruct
```

基座模型对比：

```bash
./eval_finetune.sh \
  --adapter-dir data/adapters/qwen25-coder-3b \
  --base-model /path/to/Qwen2.5-Coder-3B-Instruct \
  --no-adapter
```

结果写入 `data/eval_results/*.jsonl`。检查重点：

- 中文是否自然、完整
- C++ 输出是否包含 `#include`、`main`、排序逻辑
- Python 代码块的 `python_syntax_ok` 是否为 `true`
- adapter 版本是否比基座模型更符合目标风格

评测前建议停止训练，避免显存不足。

---

## 测试

```bash
python -m unittest discover -s tests -v
```

当前包含 7 项测试，覆盖配置解析、语料流式解压、样本格式、模型前向、tokenizer roundtrip 等。

---

## 常见问题

### 为什么 5GB 数据效果仍然有限？

5GB 是压缩语料大小；合成数据模板重复度较高，小模型容量也有限。提升效果的关键是使用真实开源代码、增加指令数据、延长上下文，并改为微调已有代码大模型。

### 下载数据报 401 / gated？

需要先接受 Hugging Face 数据集条款，然后运行 `hf auth login` 或设置 `HF_TOKEN`。

### 显存不足？

减小 `--batch-size`、`--block-size`、`--micro-batch` 或 `--max-seq-len`，增加梯度累积；也可改用 3B 模型或更小配置。

### CPU 训练太慢？

先用小步数验证流程。正式训练建议使用 CUDA 显卡。

### 生成结果重复或乱码？

增加训练步数，改善语料质量，降低 temperature，并使用更明确的 prompt。

---

## Issues 自动同步到 Wiki

仓库提供 GitHub Actions 工作流，可将 Issues 自动同步到 Wiki：

- 触发时机：Issue 创建、编辑、关闭、重开、添加/移除标签，以及手动触发
- Wiki 页面：每条 Issue 生成一个页面，并生成 `Issues.md` 索引
- 同步位置：`Issues/00001-title.md`、`Issues/00002-title.md` ...

首次使用需要：

1. 在 GitHub 仓库 `Settings → General → Features` 中启用 Wikis。
2. 确认 Actions 具有 `contents: write` 权限。
3. 如果默认 `GITHUB_TOKEN` 无法推送 Wiki，创建 Personal Access Token，并添加仓库 Secret `WIKI_TOKEN`。

工作流文件：

```text
.github/workflows/issues-to-wiki.yml
```

本地预览（不推送）：

```bash
python scripts/issues_to_wiki.py \
  --repo Mpple-123456/MppleOpenSourceAI \
  --token "$GITHUB_TOKEN" \
  --dry-run
```

页面会生成到 `wiki-preview/`。

---

## 合规说明

- 项目代码采用 [MIT License](LICENSE)。
- 外部训练数据、教程内容和开源代码受各自许可证约束。
- 下载脚本默认过滤宽松许可证，但仍需使用者自行复核。
- 不建议将受限制许可证的数据或生成结果用于商业用途，除非已获得相应授权。
