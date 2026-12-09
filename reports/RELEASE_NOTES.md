# 整理与验证记录

整理日期：2026-12-09。

## 版本选择

以 `medical-sft-10k-run1` 为交付实验。原 `test_lora_final.py` 选择的是 `adapter-final`，因此发布版继续默认加载 final。另保留验证 loss 更低的 best，二者不混称为同一权重。

- final：第 2,500 步，验证 loss 1.9732836266107197。
- best：第 2,250 步，验证 loss 1.972853549272765。

`medical-lora-smoke` 和 500 样本的 `medical-sft-v1` 属于前期实验，保留在原始目录，不纳入发布包。早期 `prepare_huatuo.py`、`test.py`、仅运行基座的 `medical_chat.py` 也不再作为发布入口。

## 文件整理

| 原文件 / 产物 | 发布版本 |
| --- | --- |
| clean_huatuo.py | prepare_data.py：保留清洗算法，调整默认数量、路径，增加防覆盖 |
| train_sft.py | train.py：保留训练流程，调整默认参数、路径，保存后续运行配置并防覆盖 |
| test_lora_final.py | chat.py + runtime.py：可配置路径、单次提问、基座模式、上下文限制 |
| compare_answers.py | compare.py：复用统一生成逻辑，增加输入校验和防覆盖 |
| adapter-final / adapter-best | adapters/final / adapters/best：原始 safetensors 不变，配置中的基座路径改为公开模型 ID |
| metrics / val_log / cleaning_report | reports/：保留真实指标，替换原机器路径；最终 loss 补自最后一行验证日志 |

没有复制 tokenizer 副本，因为运行使用基座的 AutoProcessor；没有复制 PEFT 自动生成的空白模型卡。模型与数据来源写入主 README 和 THIRD_PARTY。

## 已完成的验证

1. 全部 7 项单元测试通过：首轮提取、敏感标记过滤、规范化去重键、确定性且不重叠的数据划分、回答及结束符标签、整条跳过超长样本、全空数据报错。
2. 使用原始 Huatuo JSONL 重新运行清洗，生成 10,000 / 200 / 200 划分；三个文件与原 `cleaned_10k` 文件的 SHA-256 完全相同。
3. final / best 的 safetensors 与原件 SHA-256 一致；见 `source_sha256.json`。
4. 在现有 CUDA 环境上加载基座与 final，使用人工虚构的格式示例完成一次禁用 / 启用 adapter 的生成对比，每次上限 24 tokens，进程成功退出。
5. 通过 `chat.py --adapter adapters/best --question ...` 完成 best 的单次 GPU 推理，生成 24 tokens，进程成功退出。
6. Python 源码语法、JSON 文件及文档本地链接检查通过。

GPU 检查是运行链路测试，没有使用真实患者输入，未做医学内容打分，生成长度也不代表完整问答评测。此处不将这些输出当作项目效果展示或准确率证据。

## 复现边界

没有重新训练 10,000 样本，也没有重新测算训练 loss。现有统计来自历史文件。

原实验未保存完整启动参数、基座仓库 commit、优化器状态和当时的完整依赖锁定文件。发布配置将已确认项与从代码重建项分开记录。

依赖版本来自整理时已安装且通过推理的环境。未在全新虚拟环境重新安装，也未验证 Linux / macOS。Windows 运行时使用 PyTorch 参考实现，缺少可选加速内核会显示性能提示，但本次测试成功。

原始 `llm` 目录未修改；发布包没有包含本次验证生成的数据副本、缓存或运行输出。尚未推送到 GitHub。
