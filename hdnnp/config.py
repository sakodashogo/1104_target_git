"""
hdnnp.config

Configuration parameters for the HDNNP model and symmetry-function calculations.
"""

from pathlib import Path
from typing import List, Tuple, Any, Dict, Union, Optional

# ------------------------------------------------------------------
# Project Structure Configuration
# ------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "chkpt"
SPLITS_FILENAME: str = "splits.json"
TRAINED_MODEL_FILENAME: str = "model_fullbatch.pt"
SF_RANGE_FILENAME: str = "sf_range.pt"

# ------------------------------------------------------------------
# Execution Environment
# ------------------------------------------------------------------
DEVICE: str = "auto"
CPU_USAGE_RATIO: float = 0.40
NUMERICAL_EPSILON: float = 1e-8

# ------------------------------------------------------------------
# Data Extraction Configuration (for run_extract.py)
# ------------------------------------------------------------------
NPZ_FILENAME_FORMAT: str = "{prefix}_frame{frame_num:04d}.npz"

# ------------------------------------------------------------------
# Data Splitting Configuration (for make_splits.py)
# ------------------------------------------------------------------
SPLIT_SEED: int = 1234
SPLIT_TRAIN_FRACTION: float = 0.8
SPLIT_VALID_FRACTION: float = 0.1

# ------------------------------------------------------------------
# DataLoader Configuration
# ------------------------------------------------------------------
DATALOADER_TRAIN_BATCH_SIZE: int = 64
DATALOADER_INFER_BATCH_SIZE: int = 128
DATALOADER_SHUFFLE_TRAIN: bool = False
DATALOADER_SHUFFLE_INFER: bool = False
DATALOADER_NUM_WORKERS: int = 0
DATALOADER_PIN_MEMORY: bool = True

# ------------------------------------------------------------------
# Symmetry Function Configuration
# ------------------------------------------------------------------
R_CUT: float = 4.0
G2_RS: List[float] = [0.0]
G2_ETA: List[float] = [0.01, 0.05, 0.1]
G3_ETA: List[float] = [0.01, 0.1]
G3_LAM: List[int] = [1, -1]
G3_ZET: List[float] = [1.0, 4.0]
SPECIES: Tuple[str, ...] = ("Al", "Fe", "Pt")
Z2ELEMENT: Dict[int, str] = {13: "Al", 26: "Fe", 78: "Pt"}

# ------------------------------------------------------------------
# Model Configuration
# ------------------------------------------------------------------
HIDDEN_LAYERS: List[int] = [20, 20]
USE_DROPOUT: bool = False
DROPOUT_RATE: float = 0.001

# ------------------------------------------------------------------
# Surrogate Design Configuration (★ 新設 ★)
# ------------------------------------------------------------------
#: 候補構造生成時の格子定数の分割数
SURROGATE_DESIGN_LATTICE_STEPS: int = 10
#: 候補構造生成時の c/a 比の分割数
SURROGATE_DESIGN_CA_RATIO_STEPS: int = 4
#: 候補構造生成時の最大歪み (例: 0.05 = 5%)
SURROGATE_DESIGN_MAX_STRAIN: float = 0.05
#: 候補構造生成時の歪みの刻み数 (0から最大歪みまで)
SURROGATE_DESIGN_STRAIN_STEPS: int = 5 # (0, max/2, max のような歪み)

# ------------------------------------------------------------------
# Training Configuration
# ------------------------------------------------------------------
USE_FORCE_TRAINING: bool = True
EXTRAPOLATION_CHECK_ENABLED: bool = True
SET_RANDOM_SEED: bool = False
RANDOM_SEED_VALUE: int = 42
OPTIMIZER_NAME: str = "LBFGS"
OPTIMIZER_PARAMS: Dict[str, Any] = {
    "LBFGS": {
        "lr": 0.1,
        "max_iter": 200,
        "line_search_fn": "strong_wolfe",
        "history_size": 100,
        "tolerance_grad": 1e-7,
        "tolerance_change": 1e-9,
    },
    "Adam": {
        "lr": 1e-3,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0,
    },
    "SGD": {
        "lr": 1e-2,
        "momentum": 0.9,
        "weight_decay": 0,
    }
}
TRAIN_MAX_ITERATIONS: int = 200
LOSS_ALPHA_E: float = 1.0
LOSS_BETA_F: float = 1.0
EARLY_STOPPING_ENABLED: bool = True
EARLY_STOPPING_MONITOR: str = "loss"
EARLY_STOPPING_PATIENCE: int = 10
EARLY_STOPPING_MIN_DELTA: float = 1e-7
EARLY_STOPPING_TARGET_VALUE: Optional[float] = None
EARLY_STOPPING_MODE: str = "min"

# ------------------------------------------------------------------
# Plotting Configuration
# ------------------------------------------------------------------
PLOT_DPI: int = 300
PLOT_ENERGY_SCATTER_TRAIN_FILENAME: str = "energy_scatter_train.png"
PLOT_RMSE_ENERGY_TRAIN_FILENAME: str = "rmse_energy_vs_iter_train.png"
PLOT_RMSE_FORCE_TRAIN_FILENAME: str = "rmse_force_vs_iter_train.png"
PLOT_ENERGY_VS_STRUCT_TRAIN_INFER_FILENAME: str = "energy_vs_structure_train_infer.png"
PLOT_ENERGY_SCATTER_TEST_INFER_FILENAME: str = "energy_scatter_infer_test.png"
PLOT_ENERGY_VS_STRUCT_TEST_INFER_FILENAME: str = "energy_vs_structure_test_infer.png"
PLOT_FORCE_COMPONENTS_SCATTER_TEST_INFER_FILENAME: str = "force_components_scatter_infer_test.png"
PLOT_FORCE_ERROR_HISTOGRAM_TEST_INFER_FILENAME: str = "force_error_histogram_infer_test.png"