# Medical-Qwen LoRA

基于 **Qwen3.5-2B** 与 **HuatuoGPT-sft-data-v1** 的中文医疗问答 LoRA 微调实验，提供数据清洗、监督微调、命令行对话及基座 / LoRA 回答对比。

项目采用未量化的 BF16 基座，使用 PEFT 训练小型 LoRA 适配器。现有主实验完成了 10,000 条单轮问答训练；此仓库整理了该实验的最终交付版本。

> 用于学习和研究。生成内容未经临床验证，不能用于真实诊断、处方或替代专业诊疗。验证 loss 下降不代表医疗正确率或安全性提升。

## 项目概览

| 项目 | 内容 |
| --- | --- |
| 基座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) |
| 数据来源 | [FreedomIntelligence/HuatuoGPT-sft-data-v1](https://huggingface.co/datasets/FreedomIntelligence/HuatuoGPT-sft-data-v1) |
| 任务 | 中文单轮医疗问答 SFT；推理端可保留近期对话 |
| 微调方式 | BF16 LoRA，r=8，alpha=16，dropout=0 |
| 目标模块 | 语言模型中 6 个完整注意力层的 q_proj / v_proj，共 12 个模块 |
| 数据划分 | train 10,000 / validation 200 / test 200 |
| 主实验 | medical-sft-10k-run1，1 epoch，2,500 个优化器步 |
| 默认交付权重 | adapters/final；另附 adapters/best |
| 本机验证环境 | Windows、Python 3.14.5、RTX 5060 Laptop GPU、CUDA 版 PyTorch |

这是对 Qwen 基座使用华佗公开问答数据进行的微调，**没有使用 HuatuoGPT 模型权重作为基座**。名称中的 Qwen3.5 是系列名，本项目对应的参数规模为 2B。

## 目录

```text
medical-qwen-lora/
├── README.md
├── chat.py                    # 交互对话 / 单次问题 / 基座模式
├── runtime.py                 # 统一模型加载与生成逻辑
├── prepare_data.py            # 本地原始数据清洗、去重、抽样、划分
├── train.py                   # BF16 LoRA SFT
├── compare.py                 # 相同提示与解码参数的基座 / LoRA 对比
├── requirements.txt
├── THIRD_PARTY.md              # 上游来源和许可说明
├── adapters/
│   ├── final/                 # 第 2,500 步；默认沿用原最终推理版本
│   └── best/                  # 第 2,250 步；按验证 loss 选出
├── configs/experiment.json     # 已确认配置和原记录缺失项
├── data/example.jsonl          # 人工虚构的格式示例
├── reports/                   # 真实实验指标、清洗统计、来源哈希、整理记录
└── tests/                     # 数据处理与训练标签验证
```

每份 adapter 权重约 1.60 MiB；需要与基座一起加载，不能独立运行。仓库不包含基座、原始问答数据、缓存或虚拟环境。Tokenizer / Processor 从基座目录加载。

## 快速开始

以下命令从仓库根目录运行，使用 Windows PowerShell。默认所有相对路径均相对于当前工作目录。也可用 `--model` / `--adapter` 指定绝对路径。

### 1. 安装环境

整理时验证的环境为 Python 3.14.5、torch 2.11.0+cu128，其他核心依赖固定在 `requirements.txt`。新环境安装步骤如下；其他版本组合未在本次整理中验证。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

代码要求支持 BF16 的 NVIDIA GPU。8 GB 级显存上的可用上下文和生成长度受其他显存占用影响，出现 OOM 时优先缩短输入、生成长度或训练 `--max-length`。本项目不自动切换到 4-bit 量化。尽管实验仅处理文本，基座的 AutoProcessor 仍使用视觉处理组件，因此安装匹配版本的 torchvision 和 Pillow。

### 2. 准备基座

从上游下载完整模型目录：

```powershell
.\.venv\Scripts\hf.exe download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
```

也可以直接复用已有模型目录。加载时使用 `local_files_only=True`，运行推理不会自动联网下载。

### 3. 运行对话

```powershell
.\.venv\Scripts\python.exe chat.py
```

本机已有 `D:\llm` 环境时，无需复制数 GB 的基座或重新安装：

```powershell
D:\llm\.venv\Scripts\python.exe chat.py --model D:\llm\models\Qwen3.5-2B
```

`exit` / `quit` 退出，`clear` 清空历史。默认保留最近 3 轮，贪心解码、关闭 thinking，最多生成 256 tokens；输入默认上限为 2,048 tokens，过长时提示缩短或清空历史。沿用原最终脚本的提示格式，没有额外注入系统提示。

其他用法：

```powershell
# 单次生成，适合脚本调用
.\.venv\Scripts\python.exe chat.py --question "请介绍你能提供哪些类型的健康信息。"

# 使用验证 loss 最低的检查点
.\.venv\Scripts\python.exe chat.py --adapter adapters/best

# 运行未经 LoRA 微调的基座
.\.venv\Scripts\python.exe chat.py --base
```

## 数据与训练

从上游取得原始 JSONL，保留文件名 `HuatuoGPT_sft_data_v1.jsonl`：

```powershell
.\.venv\Scripts\hf.exe download FreedomIntelligence/HuatuoGPT-sft-data-v1 HuatuoGPT_sft_data_v1.jsonl --repo-type dataset --local-dir data/raw
.\.venv\Scripts\python.exe prepare_data.py --input data/raw/HuatuoGPT_sft_data_v1.jsonl --out data/processed --train 10000 --val 200 --test 200 --seed 3407
```

清洗逻辑：仅取每段对话的首个问答对；做 Unicode 和空白归一化、字符长度过滤，以及手机号 / 邮箱 / URL / 身份证号模式过滤；按规范化问题去重；在全部可用记录上做蓄水池抽样并确定性划分。

历史清洗记录共扫描 226,042 行，留下 138,782 条可用且去重的问题，再抽取 10,400 条。详见 [清洗统计](reports/cleaning_report.json)。规则过滤不等于完整脱敏或医学事实审核，也不能保证语义近重复完全隔离。

处理后的每条记录格式为 `{"user": "问题", "assistant": "回答"}`。训练前检查生成的 `review_samples.jsonl` 和各划分的数据质量。仓库中的 `data/example.jsonl` 仅用于字段演示。

```powershell
.\.venv\Scripts\python.exe train.py --model models/Qwen3.5-2B --train data/processed/train.jsonl --val data/processed/val.jsonl --out outputs/medical-sft --epochs 1 --max-train 10000 --max-val 200 --max-length 384 --grad-accum 4 --lr 0.0001 --eval-every 250 --seed 3407
```

训练每次处理 1 条样本，梯度累积后更新；仅对回答 tokens 计算损失，超长样本整体跳过，不静默截断。使用梯度检查点、AdamW、学习率预热与余弦衰减。只训练指定 LoRA 参数。

该命令基于留存代码默认值与日志重建，用于继续实验；**历史完整启动命令没有保存，不能保证逐位复现旧权重**。已确认项和未确认项见 [experiment.json](configs/experiment.json)。本次整理已核验同一原始数据经清洗产生的三个划分与历史文件的 SHA-256 一致。

新训练写入 `run_config.json`、`metrics.json`、`val_log.csv`、`adapter-final/`，以及验证 loss 优于初始值时的 `adapter-best/`。输出目录非空时拒绝覆盖。只保存 adapter 和 tokenizer，不保存优化器 / 调度器状态，不能据此完整断点续训。

## 已有实验结果

下表来自保留的训练日志，未在整理时重新训练：

| 检查点 | 优化器步数 | 验证 loss |
| --- | ---: | ---: |
| 训练前 | 0 | 2.595596 |
| 最佳 adapter | 2,250 | 1.972854 |
| 最终 adapter | 2,500 | 1.973284 |

验证集包含 200 条样本；历史记录显示训练和验证均未因长度被跳过。原始数值见 [metrics.json](reports/metrics.json) 与 [val_log.csv](reports/val_log.csv)。默认选择 final 是为了保留原最终推理脚本的选择，**不表示它的验证 loss 最低**。

当前没有留存正式的测试集回答对比或医学准确率评估，因此本仓库不报告准确率、诊断效果或临床安全性结论。推理端支持历史上下文，不代表模型接受过多轮问诊训练；本实验也未微调视觉能力或所有注意力模块。

## 基座 / LoRA 对比

```powershell
.\.venv\Scripts\python.exe compare.py --model models/Qwen3.5-2B --adapter adapters/final --test data/processed/test.jsonl --out outputs/test_comparison.jsonl --limit 10
```

脚本在同一模型上禁用 / 启用 adapter，保持相同提示和贪心解码参数，保存 `question`、`reference`、`base`、`lora`。`--limit 10` 只抽取文件开头的 10 条；完整对比 200 条时设为 `--limit 200`。输出文件已存在时拒绝覆盖。不要反复依据测试集调参；数据中的参考回答本身也不是经过独立审核的医学金标准。

## 检查与发布

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

检查内容包括清洗、去重键、确定性划分、划分隔离及回答标签掩码。整理时还验证了 adapter 与原件哈希一致、数据划分复现，以及本机 GPU 的基座 / final 推理。详细范围见 [整理记录](reports/RELEASE_NOTES.md)。没有重新执行完整训练，也没有在全新虚拟环境中重新安装验证。

提交到 GitHub 时以此目录为仓库根目录；`.gitignore` 已排除本地数据、模型、环境和运行产物。两个小型 adapter 权重作为发布内容保留，可直接随仓库提交。首次推送前自行创建 GitHub 仓库，并设置远程地址：

```powershell
git init
git add .
git commit -m "Initial Medical-Qwen LoRA release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/medical-qwen-lora.git
git push -u origin main
```

## 来源与许可

感谢 Qwen 团队与 FreedomIntelligence / HuatuoGPT 项目。上游链接及许可文件见 [THIRD_PARTY.md](THIRD_PARTY.md)。本仓库尚未为作者代码与 LoRA 权重指定独立开源许可证；公开到 GitHub 不自动授予复用许可，正式开源时请由作者选择适用的许可证。
