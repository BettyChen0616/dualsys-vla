"""Record preserved JSONL training metrics in SwanLab, including pre-integration runs."""
import argparse
import json
from pathlib import Path
from simplevla.rl.metrics import Metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.pop('wandb', None)
    config.setdefault('swanlab', {'enabled': True, 'mode': 'auto', 'project': 'simplevla-rl'})
    config['swanlab'].setdefault('group', args.source.parent.parent.name)
    config['swanlab'].setdefault('name', f"{args.source.parent.parent.name}-update{config['update_index']}")
    recorder = Metrics(config, args.out)
    for line in args.source.read_text().splitlines():
        row = json.loads(line)
        row.pop('time_beijing', None)
        recorder.log(row)
    summary = json.loads(args.summary.read_text()) if args.summary else {'imported': True}
    recorder.finish(summary)


if __name__ == '__main__':
    main()
