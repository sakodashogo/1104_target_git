#!/bin/bash

# ======================================================================
# run_targeted_expansion_cycle.sh (v6 - VASP計算対象をテンプレートのみに限定)
#
# ターゲット・ドリブンな訓練データ拡張のサイクルを自動実行する統括スクリプト。
# VASP計算、データ抽出、splits.jsonの更新、RMSEによる終了判定を含む。
#
# 実行フロー:
# (ループ開始)
# 1. (再)学習 (run_train.py)
# 2. 推論と外挿検知 (run_infer.py)
# 3. 被覆ギャップ分析 (analyze_coverage_gaps.py)
# 4. キーモチーフ抽出 (extract_key_motifs.py)
# 5. 代理構造設計 (design_surrogate_structures.py)
# 6. [自動化] (テンプレートの)代理構造のVASP計算実行と完了待機
# 7. [自動化] VASP結果を .npz に抽出 (run_extract.py --case-dir)
# 8. [自動化] splits.json を更新 (make_splits.py --update)
# 9. [自動化] RMSEを評価し、閾値以下ならループ終了
# (ループ終了)
# ======================================================================

# --- 安全設定 ---
set -euo pipefail

# --- PROJECT_ROOT の定義 ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT="${SCRIPT_DIR}"

# --- ユーザー設定: 自動化サイクルの制御 ---
MAX_CYCLES=20      # 最大サイクル回数
RMSE_THRESHOLD=0.0001  # 終了閾値 (eV/atom) (テストデータのエネルギーRMSE)

# --- ユーザー設定: VASP実行環境 ---
VASP_CMD="mpirun -np 32 vasp_std" # VASP実行コマンド (nohupはスクリプト内で制御)
VASP_TEMPLATE_DIR="${PROJECT_ROOT}/vasp_templates" # INCAR(テンプレート), POTCAR(AlFePt) が格納されたディレクトリ

# ----------------------------------------------------------------------
# --- スクリプト本体 (ここからは通常変更不要) ---
# ----------------------------------------------------------------------

# --- プロジェクトルートの検証 ---
if [ ! -f "${PROJECT_ROOT}/hdnnp/config.py" ]; then
    echo "エラー: プロジェクトルートの検出に失敗しました。" >&2
    echo "PROJECT_ROOTが \"${PROJECT_ROOT}\" に設定されていますが、hdnnp/config.py が見つかりません。" >&2
    exit 1
fi

# --- VASP入力準備スクリプトのパス ---
PREPARE_VASP_SCRIPT="${PROJECT_ROOT}/scripts/prepare_vasp_input.py"
if [ ! -f "${PREPARE_VASP_SCRIPT}" ]; then
    echo "エラー: VASP入力準備スクリプト ${PREPARE_VASP_SCRIPT} が見つかりません。" >&2
    echo "(スクリプトが scripts/prepare_vasp_input.py として保存されているか確認してください)" >&2
    exit 1
fi

# --- ディレクトリ構造の定義 ---
DATA_BASE_DIR="${PROJECT_ROOT}/data"
CYCLE_BASE_DIR="${PROJECT_ROOT}/expansion_cycles" # cycle_N の結果

# --- ログ関数 ---
# 標準出力とメインログファイルの両方に出力する
MAIN_LOG_FILE="${CYCLE_BASE_DIR}/cycle_main_$(date "+%Y%m%d_%H%M").log"
mkdir -p "${CYCLE_BASE_DIR}"
log() {
    echo -e "$(date "+%Y-%m-%d %H:%M:%S") | $1" | tee -a "${MAIN_LOG_FILE}"
}

# --- VASP実行と完了待機関数 ---
# $1: VASP計算ディレクトリ (POSCARがコピーされ、INCAR等が生成される場所)
# $2: POSCARファイルのパス
run_vasp_job() {
    # (関数内では 'local' を使用してOK)
    local calc_dir="$1"
    local poscar_file="$2"
    local job_name
    job_name=$(basename "${calc_dir}")
    
    log "  [VASP] Preparing inputs for ${job_name} in ${calc_dir}"
    mkdir -p "${calc_dir}"
    cp "${poscar_file}" "${calc_dir}/POSCAR"
    
    # INCAR(MAGMOM自動設定), KPOINTS, POTCAR を準備
    python "${PREPARE_VASP_SCRIPT}" \
        --poscar "${calc_dir}/POSCAR" \
        --template-dir "${VASP_TEMPLATE_DIR}" \
        --output-dir "${calc_dir}"
    if [ $? -ne 0 ]; then
        log "  [VASP] !!! FAILED: prepare_vasp_input.py に失敗しました (${job_name})。"
        return 1
    fi
    
    log "  [VASP] Starting VASP job for ${job_name}..."
    
    # vasp.log (監視対象) と vasp.out (標準出力) を準備
    local log_file="${calc_dir}/vasp.log"
    local out_file="${calc_dir}/vasp.out"
    
    # 実行 (nohup ... &)
    cd "${calc_dir}"
    nohup ${VASP_CMD} > "${out_file}" 2> "${log_file}" &
    local vasp_pid=$!
    cd "${PROJECT_ROOT}"
    
    log "  [VASP] Job started (PID: ${vasp_pid}). Waiting for completion (watching ${log_file})..."
    
    # 完了待機 (vasp.log の更新が止まるのを監視)
    # タイムアウト (例: 12時間)
    local timeout=43200 # 12 * 3600 seconds
    local start_time
    start_time=$(date +%s)
    local last_mod_time=0
    local current_mod_time
    
    # nohup の起動とファイルI/Oのラグを考慮して少し待つ
    sleep 5
    
    if [ -f "${log_file}" ]; then
        last_mod_time=$(stat -c %Y "${log_file}")
    else
        # vasp.log がまだ作成されていない場合
        last_mod_time=${start_time}
    fi
    
    while true; do
        # 1. PIDが存在するか確認
        if ! ps -p ${vasp_pid} > /dev/null; then
            log "  [VASP] PID ${vasp_pid} が消えました。計算が終了したか確認します。"
            break
        fi
        
        # 2. vasp.log が更新されているか確認
        if [ -f "${log_file}" ]; then
            current_mod_time=$(stat -c %Y "${log_file}")
            if [ "${current_mod_time}" -gt "${last_mod_time}" ]; then
                last_mod_time=${current_mod_time}
            fi
        fi
        
        local elapsed_mod
        elapsed_mod=$(( $(date +%s) - last_mod_time ))
        
        # ログファイルの最終更新から 3 分 (180秒) 経過したら、完了したとみなす
        # (静的計算 NSW=0 のため、ログはすぐに書き込み完了するはず)
        if [ ${last_mod_time} -ne 0 ] && [ ${elapsed_mod} -gt 180 ]; then
             log "  [VASP] vasp.log の更新が ${elapsed_mod} 秒間停止しました。計算完了とみなします。"
             # プロセスがまだ生きていればkillする（念のため）
             if ps -p ${vasp_pid} > /dev/null; then
                 log "  [VASP] Warning: PID ${vasp_pid} はまだ生きていますが、ログが停止したため kill します。"
                 kill ${vasp_pid}
             fi
             break
        fi

        # 3. タイムアウト確認
        local elapsed_total
        elapsed_total=$(( $(date +%s) - start_time ))
        if [ ${elapsed_total} -gt ${timeout} ]; then
            log "  [VASP] !!! FAILED: タイムアウト (${timeout}秒) しました。PID ${vasp_pid} を kill します。"
            kill -9 ${vasp_pid}
            return 1
        fi
        
        sleep 30 # 30秒ごとにポーリング
    done
    
    # --- (v5 修正点) ---
    # 完了確認 (OUTCAR と vasp.out に "writing wavefunctions" があるか)
    if [ ! -f "${calc_dir}/OUTCAR" ] || ! grep -q "writing wavefunctions" "${calc_dir}/vasp.out"; then
        log "  [VASP] !!! FAILED: PIDは終了しましたが、OUTCAR または vasp.out に完了メッセージ('writing wavefunctions')が見つかりません (${job_name})。"
        log "  [VASP] vasp.out の内容を確認してください: ${calc_dir}/vasp.out"
        return 1
    fi
    
    log "  [VASP] Job ${job_name} が正常に完了しました。"
    return 0
}


# --- メイン実行部 ---
log "========================================================================"
log "--- HDNNP 全自動拡張サイクル開始 ---"
log "プロジェクトルート: ${PROJECT_ROOT}"
log "最大サイクル数: ${MAX_CYCLES}"
log "終了RMSE閾値: ${RMSE_THRESHOLD} eV/atom"
log "VASPテンプレート: ${VASP_TEMPLATE_DIR}"
log "========================================================================"

# --- サイクル 0 のデータ準備 ---
# 最初のデータセット (cycle_0) は手動で準備されている必要がある
if [ ! -d "${DATA_BASE_DIR}/cycle_0/processed" ] || [ ! -f "${DATA_BASE_DIR}/cycle_0/processed/splits.json" ]; then
    log "!!! エラー: サイクル 0 のデータが見つかりません。"
    log "    ${DATA_BASE_DIR}/cycle_0/processed/ ディレクトリと"
    log "    ${DATA_BASE_DIR}/cycle_0/processed/splits.json ファイルを準備してください。"
    log "    (既存の data/processed と data/processed/splits.json を data/cycle_0/processed/ にコピーしてください)"
    exit 1
fi
if [ ! -d "${VASP_TEMPLATE_DIR}" ] || [ ! -f "${VASP_TEMPLATE_DIR}/POTCAR" ]; then
    log "!!! エラー: VASPテンプレートディレクトリが見つかりません。"
    log "    ${VASP_TEMPLATE_DIR} に POTCAR (AlFePt) と INCAR (テンプレート) を配置してください。"
    exit 1
fi


# --- メインサイクルループ ---
for i in $(seq 0 $((MAX_CYCLES - 1))); do
    log ""
    log "==================== [ サイクル $i 開始 ] ===================="
    
    CURRENT_DATA_DIR="${DATA_BASE_DIR}/cycle_${i}/processed"
    CURRENT_CHECKPOINT_DIR="${CYCLE_BASE_DIR}/cycle_${i}"
    CURRENT_LOG_FILE="${CURRENT_CHECKPOINT_DIR}/cycle_${i}_run.log"
    
    mkdir -p "${CURRENT_CHECKPOINT_DIR}"
    
    # (teeでコンソールとサイクル別ログファイルに出力)
    {
        log "使用データ: ${CURRENT_DATA_DIR}"
        log "出力先: ${CURRENT_CHECKPOINT_DIR}"

        # ---
        # 暫定対応: config.py が参照する data/processed を、
        # 現在のサイクルのデータディレクトリへのシンボリックリンクとして設定
        # ---
        rm -f "${PROJECT_ROOT}/data/processed" # 既存のリンクを削除
        ln -sfn "${CURRENT_DATA_DIR}" "${PROJECT_ROOT}/data/processed"
        log "[Symlink created: data/processed -> ${CURRENT_DATA_DIR}]"


        # --- Step 1: HDNNPモデルの学習 ---
        log "[Step 1/9] Running Training (run_train.py)..."
        # run_train.py は config.py (data/processed) を参照する
        python "${PROJECT_ROOT}/scripts/run_train.py" \
            --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
            --n-ensembles 1
        
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Training failed"; exit 1; fi

        # --- Step 2: 推論と外挿原子の特定 ---
        log "[Step 2/9] Running Inference (run_infer.py)..."
        # run_infer.py も config.py (data/processed) を参照する
        # 推論ログをファイルに保存
        INFER_LOG_FILE="${CURRENT_CHECKPOINT_DIR}/infer_cycle_${i}.log"
        python "${PROJECT_ROOT}/scripts/run_infer.py" --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" > "${INFER_LOG_FILE}" 2>&1
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Inference failed"; exit 1; fi
        
        log "[Step 2/9] Diagnosing Outliers (diagnose_outliers.py)..."
        python "${PROJECT_ROOT}/scripts/diagnose_outliers.py" --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" --log-file "${INFER_LOG_FILE}"
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Outlier diagnosis failed"; exit 1; fi

        # --- Step 3: 被覆ギャップ分析 ---
        log "[Step 3/9] Analyzing Coverage Gaps (analyze_coverage_gaps.py)..."
        # analyze_coverage_gaps.py も config.py (data/processed) を参照する
        python "${PROJECT_ROOT}/scripts/analyze_coverage_gaps.py" --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}"
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Coverage gap analysis failed"; exit 1; fi

        # --- Step 4: キーモチーフの抽出 ---
        log "[Step 4/9] Extracting Key Motifs (extract_key_motifs.py)..."
        # extract_key_motifs.py も config.py (data/processed) を参照する
        python "${PROJECT_ROOT}/scripts/extract_key_motifs.py" --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}"
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Key motif extraction failed"; exit 1; fi

        # --- Step 5: 代理構造の設計 ---
        log "[Step 5/9] Designing Surrogate Structure (design_surrogate_structures.py)..."
        python "${PROJECT_ROOT}/scripts/design_surrogate_structures.py" --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" --parallel
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Surrogate structure design failed"; exit 1; fi
        
        candidate_dir="${CURRENT_CHECKPOINT_DIR}/dft_candidates"
        
        # --- ▼▼▼ 修正点 (v6) ▼▼▼ ---
        # "best_template_" で始まる .poscar のみを検索対象にする
        log "[Step 5/9] Searching for 'best_template_*.poscar' files..."
        poscar_files=$(find "${candidate_dir}" -name "best_template_*.poscar")
        # --- ▲▲▲ 修正ここまで ▲▲▲ ---
        
        if [ -z "${poscar_files}" ]; then
            log "!!! FAILED [Cycle $i]: 'best_template_*.poscar' が dft_candidates/ に見つかりませんでした。"
            log "    design_surrogate_structures.py が失敗したか、テンプレート構造が見つからなかった可能性があります。"
            log "    サイクルを停止します。"
            exit 1
        fi
        
        # --- Step 6: [自動化] 代理構造のVASP計算 ---
        log "[Step 6/9] Running VASP Calculations (Template-Only)..."
        vasp_calc_base_dir="${CURRENT_CHECKPOINT_DIR}/dft_calculations"
        all_vasp_success=true
        
        for poscar_file in ${poscar_files}; do
            structure_name=$(basename "${poscar_file}" .poscar)
            calc_dir="${vasp_calc_base_dir}/${structure_name}"
            
            run_vasp_job "${calc_dir}" "${poscar_file}"
            if [ $? -ne 0 ]; then
                log "!!! FAILED [Cycle $i]: VASP job ${structure_name} に失敗しました。"
                all_vasp_success=false
                # (1つ失敗しても続行する)
            fi
        done
        
        if [ "${all_vasp_success}" = false ]; then
            log "!!! ERROR [Cycle $i]: VASP計算の一部が失敗しました。サイクルを停止します。"
            exit 1
        fi
        log "[Step 6/9] VASP Calculations completed."

        # --- 次のサイクルのディレクトリ準備 ---
        next_cycle_num=$((i + 1))
        NEXT_DATA_DIR_RAW="${DATA_BASE_DIR}/cycle_${next_cycle_num}/raw"
        NEXT_DATA_DIR_PROCESSED="${DATA_BASE_DIR}/cycle_${next_cycle_num}/processed"
        
        log "[Step 7/9] Preparing data for Cycle ${next_cycle_num}..."
        mkdir -p "${NEXT_DATA_DIR_RAW}"
        mkdir -p "${NEXT_DATA_DIR_PROCESSED}"
        
        # 既存データをコピー
        # (シンボリックリンクの方が高速だが、安全のためコピー)
        log "  Copying old processed data from ${CURRENT_DATA_DIR} to ${NEXT_DATA_DIR_PROCESSED}..."
        cp -r "${CURRENT_DATA_DIR}/"* "${NEXT_DATA_DIR_PROCESSED}/"
        # (raw data のコピーは .npz があれば不要なのでスキップ)
        
        # --- Step 7: [自動化] VASP結果を .npz に抽出 ---
        log "[Step 7/9] Extracting new VASP data (run_extract.py)..."
        for calc_dir in "${vasp_calc_base_dir}"/*; do
            if [ -d "${calc_dir}" ] && [ -f "${calc_dir}/OUTCAR" ]; then
                structure_name=$(basename "${calc_dir}")
                log "  Extracting ${structure_name}..."
                python "${PROJECT_ROOT}/scripts/run_extract.py" \
                    --case-dir "${calc_dir}" \
                    --out-dir "${NEXT_DATA_DIR_PROCESSED}" \
                    --name-prefix "surrogate_cycle${i}_${structure_name}"
                if [ $? -ne 0 ]; then
                    log "!!! FAILED [Cycle $i]: run_extract.py が ${structure_name} の抽出に失敗しました。"
                    exit 1
                fi
            fi
        done
        
        # --- Step 8: [自動化] splits.json を更新 ---
        log "[Step 8/9] Updating splits.json (make_splits.py --update)..."
        # NEXT_DATA_DIR_PROCESSED には古い splits.json がコピーされているので、
        # それを --base-splits-json として指定し、
        # ディレクトリ内の新しい .npz をスキャンして 'train' に追加する
        python "${PROJECT_ROOT}/scripts/make_splits.py" \
            --processed-dir "${NEXT_DATA_DIR_PROCESSED}" \
            --update \
            --base-splits-json "${NEXT_DATA_DIR_PROCESSED}/splits.json" \
            --splits-filename "splits.json"
        if [ $? -ne 0 ]; then
            log "!!! FAILED [Cycle $i]: make_splits.py --update に失敗しました。"
            exit 1
        fi

        # --- Step 9: [自動化] RMSEを評価し、終了判定 ---
        log "[Step 9/9] Checking termination criteria..."
        metrics_file="${CURRENT_CHECKPOINT_DIR}/metrics.json"
        if [ ! -f "${metrics_file}" ]; then
            log "!!! ERROR [Cycle $i]: metrics.json が見つかりません。run_infer.pyが失敗した可能性があります。"
            exit 1
        fi
        
        # jq を使ってTestのEnergy RMSEを取得 (jq がインストールされている必要あり)
        # ※ jq がない場合は、python -c "import json; print(json.load(open('...'))['Test']['Energy RMSE (eV/atom)'])"
        current_rmse="" # シェル変数を初期化
        if command -v jq &> /dev/null; then
            current_rmse=$(jq -r '.Test."Energy RMSE (eV/atom)"' "${metrics_file}")
        else
            log "[Warning] jq コマンドが見つかりません。Pythonを使ってRMSEを抽出します。"
            current_rmse=$(python -c "import json; print(json.load(open(r'${metrics_file}'))['Test'].get('Energy RMSE (eV/atom)', 'null'))")
        fi
        
        if [ -z "${current_rmse}" ] || [ "${current_rmse}" == "null" ]; then
             log "!!! ERROR [Cycle $i]: metrics.json から Test Energy RMSE を読み取れませんでした。"
             exit 1
        fi
        
        log "  Current Test Energy RMSE: ${current_rmse} eV/atom"
        log "  Target Threshold:         ${RMSE_THRESHOLD} eV/atom"
        
        # bc を使って浮動小数点数比較
        if (( $(echo "${current_rmse} < ${RMSE_THRESHOLD}" | bc -l) )); then
            log "--- 終了条件達成 ---"
            log "現在のRMSE (${current_rmse}) が閾値 (${RMSE_THRESHOLD}) を下回りました。"
            log "サイクル ${i} で自動化プロセスを終了します。"
            break
        else
            log "RMSEが閾値に達していません。次のサイクルに進みます。"
        fi
        
    } 2>&1 | tee "${CURRENT_LOG_FILE}"
    
    if [ $i -eq $((MAX_CYCLES - 1)) ]; then
        log "--- 最大サイクル数 (${MAX_CYCLES}) に達しました ---"
        log "自動化プロセスを終了します。"
    fi
    
done

# --- 最終シンボリックリンクを削除 ---
rm -f "${PROJECT_ROOT}/data/processed"
log "[Symlink data/processed removed]"

log "========================================================================"
log "--- HDNNP 全自動拡張サイクル終了 ---"
log "メインログ: ${MAIN_LOG_FILE}"
log "========================================================================"

exit 0