"""Shared offline BF16 inference for chat and base/LoRA comparisons."""
from pathlib import Path


def load_model(model_path, adapter_path=None):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('需要支持 BF16 的 NVIDIA GPU 和 CUDA 版 PyTorch。')
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f'基座目录不存在：{model_path}。请先下载模型或指定 --model。')
    if adapter_path:
        for filename in ['adapter_config.json', 'adapter_model.safetensors']:
            if not (Path(adapter_path) / filename).is_file():
                raise FileNotFoundError(f'缺少 adapter 文件：{Path(adapter_path) / filename}')
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, adapter_path, is_trainable=False, local_files_only=True,
        )
    model.eval()
    return processor, model


def text_message(role, text):
    return {'role': role, 'content': [{'type': 'text', 'text': text}]}


def generate(processor, model, messages, max_new_tokens=256, max_input_tokens=2048):
    import torch
    import time

    batch = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors='pt',
    )
    prompt_length = batch['input_ids'].shape[-1]
    if prompt_length > max_input_tokens:
        raise ValueError(f'输入含 {prompt_length} tokens，超过限制 {max_input_tokens}；请缩短问题或 clear 清空历史。')
    batch = batch.to('cuda')
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    tokens = output[0, prompt_length:]
    answer = processor.decode(tokens, skip_special_tokens=True).strip()
    return answer, len(tokens), elapsed
