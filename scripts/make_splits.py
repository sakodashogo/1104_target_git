#!/usr/bin/env python3
"""
scripts/make_splits.py

Generate splits.json by scanning processed .npz files automatically.

修正:
- --update モードを追加。
- --base-splits-json 引数を追加。--updateモード時に読み込む既存のsplits.jsonを指定。
- --update モード時、test/valid は固定し、train にのみ新規ファイルを追加する。
"""
import argparse
import json
import random
from pathlib import Path
import sys

# hdnnp パッケージの config をインポート

# プロジェクトルートを解決し、sys.path に追加
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
try:
    from hdnnp import config as hdnnp_config
except ImportError:
    print("Error: Could not import hdnnp.config...", file=sys.stderr)
    sys.exit(1)




def main():
    parser = argparse.ArgumentParser(
        description='Generate train/valid/test splits from processed .npz files'
    )
    parser.add_argument(
        '--processed-dir', '-p',
        type=Path,
        default=hdnnp_config.PROCESSED_DATA_DIR, # config からデフォルト値を取得
        help=f'Directory containing processed .npz files (default from config: {hdnnp_config.PROCESSED_DATA_DIR})'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=hdnnp_config.SPLIT_SEED, # config からデフォルト値を取得
        help=f'Random seed for reproducible shuffling (default from config: {hdnnp_config.SPLIT_SEED})'
    )
    parser.add_argument(
        '--train-fraction',
        type=float,
        default=hdnnp_config.SPLIT_TRAIN_FRACTION, # config からデフォルト値を取得
        help=f'Fraction of samples for training set (default from config: {hdnnp_config.SPLIT_TRAIN_FRACTION})'
    )
    parser.add_argument(
        '--valid-fraction',
        type=float,
        default=hdnnp_config.SPLIT_VALID_FRACTION, # config からデフォルト値を取得
        help=f'Fraction of samples for validation set (default from config: {hdnnp_config.SPLIT_VALID_FRACTION})'
    )
    parser.add_argument(
        '--splits-filename',
        type=str,
        default=hdnnp_config.SPLITS_FILENAME, # config からデフォルト値を取得
        help=f'Output filename for the splits JSON (default from config: {hdnnp_config.SPLITS_FILENAME})'
    )
    # --- ▼▼▼ ここから追加 ▼▼▼ ---
    parser.add_argument(
        '--update',
        action='store_true',
        help='Update an existing splits.json by adding new files to the train set instead of recreating all splits.'
    )
    parser.add_argument(
        '--base-splits-json',
        type=Path,
        default=None,
        help='Path to the existing splits.json to update (required if --update is used).'
    )
    args = parser.parse_args()

    if not args.processed_dir.is_dir():
        print(f"Error: Processed directory not found: {args.processed_dir}", file=sys.stderr)
        sys.exit(1)
        
    # Scan processed directory for .npz files
    files_in_dir = set(sorted([p.stem for p in args.processed_dir.glob('*.npz')]))
    if not files_in_dir:
        print(f"Warning: No .npz files found in {args.processed_dir}. Generating empty splits.json.", file=sys.stderr)
        splits = {'train': [], 'valid': [], 'test': []}
    
    # --- ▼▼▼ メインロジックを修正 ▼▼▼ ---
    elif args.update:
        # --- アップデートモード ---
        if not args.base_splits_json or not args.base_splits_json.exists():
            print(f"Error: --base-splits-json (value: {args.base_splits_json}) must be provided and exist when using --update.", file=sys.stderr)
            sys.exit(1)
            
        print(f"Updating splits from {args.base_splits_json}...")
        with open(args.base_splits_json, 'r', encoding='utf-8') as f:
            base_splits = json.load(f)
            
        train_files = set(base_splits.get('train', []))
        valid_files = set(base_splits.get('valid', []))
        test_files = set(base_splits.get('test', []))
        
        existing_files = train_files.union(valid_files).union(test_files)
        new_files = files_in_dir - existing_files
        
        if new_files:
            print(f"Found {len(new_files)} new .npz files. Adding to 'train' set.")
            train_files.update(new_files)
        else:
            print("No new .npz files found to add.")

        splits = {
            'train': sorted(list(train_files)),
            'valid': sorted(list(valid_files)),
            'test':  sorted(list(test_files)),
        }
        
    else:
        # --- 従来の新規作成モード ---
        print("Creating new splits from scratch...")
        files_list = sorted(list(files_in_dir)) # ソートしてからシャッフル
        random.seed(args.seed)
        random.shuffle(files_list)

        n = len(files_list)
        n_train = int(n * args.train_fraction)
        n_valid = int(n * args.valid_fraction)

        if n_train + n_valid > n:
            n_valid = n - n_train
            if n_valid < 0: n_valid = 0
            print(f"Warning: train+valid fractions > 1.0. Adjusting valid samples to {n_valid}.", file=sys.stderr)

        splits = {
            'train': sorted(files_list[:n_train]),
            'valid': sorted(files_list[n_train : n_train + n_valid]),
            'test':  sorted(files_list[n_train + n_valid:]),
        }
    # --- ▲▲▲ 修正ここまで ▲▲▲ ---

    # Save splits.json
    out_path = args.processed_dir / args.splits_filename
    try:
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(splits, f, indent=2, ensure_ascii=False)
        print(f"splits.json saved to: {out_path}")
        print(f" Counts -> train: {len(splits['train'])}, valid: {len(splits['valid'])}, test: {len(splits['test'])}")
    except IOError as e:
        print(f"Error: Could not write splits file to {out_path}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()