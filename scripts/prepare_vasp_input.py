#!/usr/bin/env python3
"""
scripts/prepare_vasp_input.py

VASP計算用の入力ファイル (INCAR, KPOINTS, POTCAR) を準備する。
特に、POSCARを読み取り、原子数に基づいてINCARのMAGMOMタグを自動設定する。
"""

import sys
import argparse
from pathlib import Path
import re

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase.io import read
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# --- テンプレート ---

# KPOINTS (3x3x3 Gamma)
KPOINTS_TEMPLATE = """Automatic mesh
0
Gamma
3 3 3
0 0 0
"""

# INCAR (IBRION=-1, NSW=0 の静的計算)
INCAR_TEMPLATE = """# --- 1. 計算タイプと基本設定 ---
IBRION = -1
NSW = 0
ISPIN = 2
LORBIT = 11

# --- 2. 電子状態設定 (HDNNP訓練データ用の高精度設定) ---
EDIFF = 1E-6
ENCUT = 520
PREC = Accurate
LREAL = .FALSE.

# --- 3. 交換相関汎関数とk点サンプリング ---
GGA = PE
ISMEAR = 1
SIGMA = 0.2

# --- 4. 磁気モーメントの初期値 (この行は自動的に上書きされます) ---
MAGMOM = 1*0.0
"""

def generate_magmom_string(atoms, magmom_map):
    """
    ASEのAtomsオブジェクトから原子数をカウントし、MAGMOM文字列を生成する。
    """
    symbols = atoms.get_chemical_symbols()
    counts = {el: symbols.count(el) for el in sorted(list(set(symbols)))}
    
    magmom_parts = []
    # Al, Fe, Pt の順序を（ある程度）維持しつつ、POSCAR内の全元素をカバーする
    ordered_elements = []
    for el in ['Al', 'Fe', 'Pt']:
        if el in counts:
            ordered_elements.append(el)
    # 上記以外（もしあれば）を追加
    for el in sorted(counts.keys()):
        if el not in ordered_elements:
            ordered_elements.append(el)
            
    for el in ordered_elements:
        count = counts[el]
        mag = magmom_map.get(el, 0.0)
        magmom_parts.append(f"{count}*{mag}")
        
    return " ".join(magmom_parts)

def main():
    parser = argparse.ArgumentParser(description="Prepare VASP input files (INCAR, KPOINTS, POTCAR) with dynamic MAGMOM.")
    parser.add_argument('--poscar', type=Path, required=True, help="Path to the input POSCAR file.")
    parser.add_argument('--template-dir', type=Path, required=True, help="Directory containing template INCAR (optional) and POTCAR.")
    parser.add_argument('--output-dir', type=Path, required=True, help="Directory to write the final INCAR, KPOINTS, and POTCAR.")
    args = parser.parse_args()

    # --- 1. 出力ディレクトリ作成 ---
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --- 2. POSCAR読み込み & MAGMOM生成 ---
    try:
        atoms = read(args.poscar, format='vasp')
    except Exception as e:
        print(f"Error: Could not read POSCAR file {args.poscar} using ASE: {e}", file=sys.stderr)
        sys.exit(1)

    # ユーザー指定の磁気モーメントマップ
    magmom_map = {
        'Al': 0.0,
        'Fe': 2.5,
        'Pt': 0.6,
    }
    magmom_str = generate_magmom_string(atoms, magmom_map)
    print(f"Generated MAGMOM string for {args.poscar.name}: {magmom_str}")

    # --- 3. INCAR の準備 ---
    template_incar_path = args.template_dir / "INCAR"
    incar_content = INCAR_TEMPLATE # デフォルトテンプレートを使用
    if template_incar_path.exists():
        print(f"Using INCAR template from: {template_incar_path}")
        incar_content = template_incar_path.read_text(encoding='utf-8')
    else:
        print("Using default INCAR template (static calculation).")

    # MAGMOM行を正規表現で置換
    # (行頭が#でない)MAGMOMで始まる行を探す
    incar_content_updated = re.sub(
        r"^(?!#)\s*MAGMOM\s*=\s*.*",  # 行頭の空白、=前後の空白を許容
        f"MAGMOM = {magmom_str}",     # 新しいMAGMOM行
        incar_content,
        count=1,                     # 最初の一致のみ
        flags=re.MULTILINE | re.IGNORECASE
    )
    
    # もし置換が失敗（MAGMOM行が元々存在しない）した場合、末尾に追加
    if f"MAGMOM = {magmom_str}" not in incar_content_updated:
        print("Warning: MAGMOM tag not found in template INCAR. Appending to the end.")
        incar_content_updated += f"\nMAGMOM = {magmom_str}\n"

    (args.output_dir / "INCAR").write_text(incar_content_updated, encoding='utf-8')

    # --- 4. KPOINTS の準備 ---
    (args.output_dir / "KPOINTS").write_text(KPOINTS_TEMPLATE, encoding='utf-8')

    # --- 5. POTCAR の準備 ---
    template_potcar_path = args.template_dir / "POTCAR"
    if not template_potcar_path.exists():
        print(f"Error: POTCAR template not found at {template_potcar_path}", file=sys.stderr)
        sys.exit(1)
        
    # POTCARはコピーする (Path.link_to or shutil.copy)
    import shutil
    shutil.copy(template_potcar_path, args.output_dir / "POTCAR")

    print(f"Successfully prepared VASP inputs in: {args.output_dir}")

if __name__ == '__main__':
    main()