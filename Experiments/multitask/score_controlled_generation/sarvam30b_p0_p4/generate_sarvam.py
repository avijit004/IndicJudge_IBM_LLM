"""Generate P0–P4 for 200 frozen benchmark items per language (50 per task)."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dataset import load_inputs
from generate import generate_selected, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--cap-reasoning', action='store_true',
                        help='Request a 1024-token reasoning budget and use results_capped/')
    parser.add_argument('--limit', type=int, help='Maximum new requests this run')
    parser.set_defaults(model='sarvam30b', api_model=None, languages=None, tasks=None,
                        prompts=['P0', 'P1', 'P2', 'P3', 'P4'], show_responses=False,
                        output_dir=HERE / 'results')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    inputs = load_inputs()
    config = load_config(HERE / 'config.json', ('sarvam30b',))
    if args.cap_reasoning:
        args.output_dir = HERE / 'results_capped'
        config['models']['sarvam30b']['parameters'].update(
            reasoning_budget_tokens=1024,
            reasoning_budget_message='Finish thinking now and give the requested candidate response.')
    return generate_selected(args, inputs, config)


if __name__ == '__main__':
    sys.exit(main())
