"""Interactive or single-question Medical-Qwen inference."""
import argparse
from runtime import generate, load_model, text_message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='models/Qwen3.5-2B')
    parser.add_argument('--adapter', default='adapters/final')
    parser.add_argument('--base', action='store_true', help='Run the base model without LoRA')
    parser.add_argument('--question', help='Generate once and exit')
    parser.add_argument('--keep-turns', type=int, default=3)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--max-input-tokens', type=int, default=2048)
    args = parser.parse_args()
    if args.keep_turns < 0 or min(args.max_new_tokens, args.max_input_tokens) <= 0:
        parser.error('keep-turns 必须非负；token 限制必须为正数。')
    print('Medical-Qwen：医疗问答研究演示，输出不能替代专业诊疗。')
    processor, model = load_model(args.model, None if args.base else args.adapter)
    print('模型就绪。exit 退出，clear 清空历史。')
    history = []
    while True:
        try:
            question = args.question if args.question is not None else input('\n用户：').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {'exit', 'quit'}:
            break
        if question.lower() == 'clear':
            history.clear()
            print('已清空历史。')
            if args.question is not None:
                break
            continue
        if not question.strip():
            if args.question is not None:
                parser.error('question 不能为空。')
            continue
        user_message = text_message('user', question)
        retained = history[-args.keep_turns * 2:] if args.keep_turns else []
        try:
            answer, count, elapsed = generate(
                processor, model, retained + [user_message],
                args.max_new_tokens, args.max_input_tokens,
            )
        except ValueError as exc:
            if args.question is not None:
                raise
            print(exc)
            continue
        print(f'\nMedical-Qwen：{answer}\n[生成 {count} tokens，耗时 {elapsed:.1f}s]')
        history = (retained + [user_message, text_message('assistant', answer)])[-args.keep_turns * 2:] if args.keep_turns else []
        if args.question is not None:
            break


if __name__ == '__main__':
    main()
