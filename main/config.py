"""
All hyperparameters and run settings in one place. Edit values here.

A command-line option with the same name overrides a value for one run, e.g.
    python training_local.py --lr 0.001 --dim 128
Resuming a run with changed settings is refused: use a new --run_dir.

Cluster resources (GPU, memory, time limit) are the #SBATCH lines in training_hpc.slurm,
because Slurm reads them before Python starts.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- data and runs
KG_PATH = str(PROJECT_DIR / "Dataset")  # zip file or folder
SEEDS = [0, 1, 2, 3, 4]         # one full train + test per seed, each with its own split
MIN_SEEDS = 5                   # the test summary warns below this

# ----------------------------------------------------------------------------- split
VAL_FRAC = 0.1                  # share of drug-disease pairs held out for validation
TEST_FRAC = 0.1                 # share of drug-disease pairs held out for testing
EVAL_NEGATIVES = 5              # random negatives per held-out positive (val and test)
BLOCK_RELATED = True            # also remove training pairs on parent / child diseases of held-out pairs

# ----------------------------------------------------------------------------- model
DIM = 64                        # size of every embedding; must be divisible by HEADS
GNN_LAYERS = 2                  # R-GCN layers
HEADS = 4                       # attention heads in the Set Transformer
NUM_SAB = 1                     # Set Attention Blocks before pooling
FF_MULT = 2                     # feed-forward width inside attention blocks, times DIM
DROPOUT = 0.2

# ----------------------------------------------------------------------------- training
EPOCHS = 100
STEPS_PER_EPOCH = 10            # model updates per epoch; each hides and asks 1/STEPS of the training pairs
LR = 3e-3
WEIGHT_DECAY = 1e-3
GRAD_CLIP = 5.0
NEGATIVES_PER_POSITIVE = 5      # random negatives per asked positive during training
NEGATIVES_ALL_DRUGS = 0.5       # share of those drawn from all drugs; the rest from drugs with a training pair

# ----------------------------------------------------------------------------- validation
VAL_EVERY = 5                   # validate every n epochs (and at the last epoch)
PATIENCE = 10                   # stop after this many validations without improvement
SELECT_METRIC = "auprc"         # picks best.pt: auprc, auroc, mrr, hits@10, hits@50, hits@100, median_rank
RANK_DISEASES = 500             # at most this many diseases ranked per validation (0 = all)

# ----------------------------------------------------------------------------- testing
TOP_DRUGS = 20                  # drugs listed per disease in top_drugs.csv

# ----------------------------------------------------------------------------- memory (lower if out of memory)
EDGE_CHUNK = 1_000_000          # graph edges processed at a time
EVAL_CHUNK = 8192               # pairs scored at a time in validation and testing

# ----------------------------------------------------------------------------- machines
DEVICE = "auto"                 # auto, cpu or cuda
LOCAL_RUN_DIR = "runs/local"
LOCAL_MAX_MINUTES = None        # e.g. 110 to save and stop before 110 minutes
LOCAL_GPU_CHIP = "gfx1102"      # RX 7700S, as named by rocminfo
LOCAL_HSA_OVERRIDE = "11.0.0"   # that card has no official ROCm support
HPC_RUN_DIR = "runs/hpc"
HPC_MARGIN_MINUTES = 10         # stop this long before the Slurm time limit
HPC_FALLBACK_MINUTES = 110      # time budget if Slurm does not report the limit
