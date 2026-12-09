"""Qwen3.5-2B BF16 LoRA SFT (text-only) for a single NVIDIA GPU.

Uses AutoModelForMultimodalLM + PEFT without quantization.
Expects JSONL rows of {"user": "...", "assistant": "..."}.
Only target assistant tokens are included in the causal language modeling loss.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='models/Qwen3.5-2B')
    p.add_argument('--train', default='data/processed/train.jsonl')
    p.add_argument('--val', default='data/processed/val.jsonl')
    p.add_argument('--out', default='outputs/medical-sft')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--max-length', type=int, default=384)
    p.add_argument('--max-train', type=int, default=10000)
    p.add_argument('--max-val', type=int, default=200)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--seed', type=int, default=3407)
    return p.parse_args()


def read_records(path, limit):
    rows = []
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            q, a = d.get('user'), d.get('assistant')
            if not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip():
                raise ValueError(f'Invalid user/assistant in {path}:{n}')
            rows.append((q.strip(), a.strip()))
            if limit > 0 and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f'Empty data: {path}')
    return rows


def encode(records, tokenizer, max_length):
    im_end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if not isinstance(im_end_id, int) or im_end_id < 0 or im_end_id == tokenizer.unk_token_id:
        raise RuntimeError('Tokenizer lacks <|im_end|>. Check the Qwen3.5 tokenizer.')
    encoded, skipped = [], 0
    for question, answer in records:
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = tokenizer.encode(answer, add_special_tokens=False) + [im_end_id]
        if len(prompt_ids) + len(response_ids) > max_length or len(response_ids) < 2:
            skipped += 1
            continue
        encoded.append({
            'input_ids': prompt_ids + response_ids,
            'labels': [-100] * len(prompt_ids) + response_ids,
        })
    if not encoded:
        raise ValueError('All examples were too long or empty. Increase --max-length or filter dataset.')
    return encoded, skipped


def as_gpu_batch(sample):
    tokens = torch.tensor([sample['input_ids']], device='cuda', dtype=torch.long)
    labels = torch.tensor([sample['labels']], device='cuda', dtype=torch.long)
    return {'input_ids': tokens, 'labels': labels, 'attention_mask': torch.ones_like(tokens)}


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for sample in data:
        batch = as_gpu_batch(sample)
        output = model(**batch)
        # The internal causal LM loss is token-averaged after shifting labels.
        count = sum(label != -100 for label in sample['labels'])
        total_nll += float(output.loss.detach()) * count
        total_tokens += count
        del batch, output
    model.train()
    return total_nll / max(1, total_tokens)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; confirm GPU-enabled PyTorch installation.')
    if min(args.epochs, args.max_length, args.grad_accum, args.eval_every) <= 0:
        raise ValueError('epochs, max-length, grad-accum and eval-every must be > 0')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This training path requires BF16 support.')
    if args.lr <= 0:
        raise ValueError('lr must be positive')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Training output is not empty; choose a new --out directory.')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run_config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tokenizer = processor.tokenizer
    print('GPU:', torch.cuda.get_device_name(0))
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    )
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()

    targets = [
        name for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and 'language_model' in name
        and name.endswith(('.q_proj', '.v_proj'))
    ]
    if not targets:
        raise RuntimeError('No q_proj/v_proj targets under language_model; inspect model architecture.')
    print(f'LoRA target layers: {len(targets)} (subset: {targets[:3]})')
    config = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
        target_modules=targets, task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    raw_train = read_records(args.train, args.max_train)
    raw_val = read_records(args.val, args.max_val)
    train, skipped_train = encode(raw_train, tokenizer, args.max_length)
    val, skipped_val = encode(raw_val, tokenizer, args.max_length)
    print(f'Train {len(train)} kept / {skipped_train} skipped; val {len(val)} kept / {skipped_val} skipped')
    if len(train) < 10 or len(val) < 5:
        raise ValueError('Too few usable samples after max-length filtering.')

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    updates_per_epoch = math.ceil(len(train) / args.grad_accum)
    total_updates = updates_per_epoch * args.epochs
    warmup = max(1, int(total_updates * 0.05))

    def lr_factor(step):
        if step < warmup:
            return max(0.05, (step + 1) / warmup)
        frac = (step - warmup) / max(1, total_updates - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    print(f'Optimizer updates: {total_updates}, grad_accum={args.grad_accum}')
    initial_val = evaluate(model, val)
    print(f'Before training  val_loss={initial_val:.4f}')
    best_val = initial_val
    best_step = 0
    update_step = 0
    log_rows = []
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.shuffle(order)
        rolling_loss = 0.0
        rolling_count = 0
        optimizer.zero_grad(set_to_none=True)
        for ix, idx in enumerate(order):
            sample = train[idx]
            batch = as_gpu_batch(sample)
            result = model(**batch)
            loss = result.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch+1}, sample {ix+1}')
            rolling_loss += float(loss.detach())
            rolling_count += 1
            window_start = (ix // args.grad_accum) * args.grad_accum
            divisor = min(args.grad_accum, len(train) - window_start)
            (loss / divisor).backward()
            del batch, result, loss

            if (ix + 1) % args.grad_accum != 0 and (ix + 1) != len(train):
                continue
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update_step += 1

            if update_step % 5 == 0 or update_step == total_updates:
                avg_train = rolling_loss / max(1, rolling_count)
                rolling_count, rolling_loss = 0, 0.0
                print(f'epoch={epoch+1} step={update_step}/{total_updates} train_loss={avg_train:.4f} '
                      f'lr={optimizer.param_groups[0]["lr"]:.2e} '
                      f'peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB')
            if update_step % args.eval_every == 0 or update_step == total_updates:
                score = evaluate(model, val)
                print(f'>>> step={update_step} val_loss={score:.4f} (initial {initial_val:.4f})')
                log_rows.append({'step': update_step, 'epoch': epoch+1, 'val_loss': score})
                if score < best_val:
                    best_val = score
                    best_step = update_step
                    best_dir = out / 'adapter-best'
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    print('Saved new best adapter:', best_dir)
    final_dir = out / 'adapter-final'
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    with (out / 'val_log.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'epoch', 'val_loss'])
        writer.writeheader()
        writer.writerows(log_rows)
    metrics = {
        'initial_val_loss': initial_val,
        'best_val_loss': best_val,
        'best_step': best_step,
        'final_step': update_step,
        'train_examples': len(train),
        'val_examples': len(val),
        'skipped_train': skipped_train,
        'skipped_val': skipped_val,
        'model_path': args.model,
        'base_weights_overwritten': False,
        'notes': 'Loss is not a clinical safety or correctness metric. Adapter snapshots are not full optimizer-state resumable checkpoints.',
    }
    (out / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print('FINAL:', json.dumps(metrics, ensure_ascii=False))
    print('Original model folder was NOT overwritten.')


if __name__ == '__main__':
    main()
