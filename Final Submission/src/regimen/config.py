"""
All hyperparameters and run settings in one place. Edit values here.

A command-line option with the same name overrides a value for one run, e.g.
    python scripts/train_local.py --lr 0.001 --dim 128
Resuming a run with changed settings is refused: use a new --run_dir.

Cluster resources (GPU, memory, time limit) are the #SBATCH lines in slurm/train.slurm,
because Slurm reads them before Python starts.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]   # the repository root
DATA_DIR = PROJECT_DIR / "data"


def local_graph(path) -> str:
    """The graph folder of this name inside data/, if there is one; else `path`."""
    own = DATA_DIR / Path(path).name
    return str(own if own.exists() else path)


# ----------------------------------------------------------------------------- data and runs
KG_PATH = str(DATA_DIR / "Dataset_v3_pheno")  # folder or zip, written by data_pipeline/build_kg.py
SEEDS = [0, 1, 2, 3, 4]         # one full train + test per seed, each with its own split
MIN_SEEDS = 5                   # the test summary warns below this

# ----------------------------------------------------------------------------- split
VAL_FRAC = 0.1                  # share of drug-disease pairs held out for validation
TEST_FRAC = 0.1                 # share of drug-disease pairs held out for testing
EVAL_NEGATIVES = 5              # random negatives per held-out positive (val and test)
BLOCK_RELATED = True            # also remove training pairs on parent / child diseases of held-out pairs
TRIAL_PAIRS = "off"             # unapproved trial pairs (phase 2+), if the graph has them:
                                #   "off"       not used
                                #   "graph"     graph edges only: the model sees them but is never trained on them
                                #   "positive"  graph edges and weak positive examples (run 3; hurt failed pairs)
TRIAL_WEIGHTS = {"PHASE_3": 0.3, "PHASE_2_3": 0.2, "PHASE_2": 0.05}  # edge weight (and loss weight if "positive").
                                # Approvals are 1. A stage left out here is not used.

# ----------------------------------------------------------------------------- which diseases are scored
MIN_APPROVED_MAIN = 3           # main result: diseases with at least this many approved drugs, not vague.
                                # All diseases are still used for training; other groups are reported separately.

# ----------------------------------------------------------------------------- drug structure features
USE_DRUG_FEATURES = True        # add each drug's structure fingerprint and type to its embedding, if the graph has them
FINGERPRINT_BITS = 1024         # must match data_pipeline/build_kg.py
DRUG_ID_DROPOUT = 0.2           # with features: share of drugs whose own embedding is hidden in a training step,
                                # so the model learns to rely on the features too

# ----------------------------------------------------------------------------- model
DIM = 64                        # size of every embedding; must be divisible by HEADS
GNN_LAYERS = 2                  # R-GCN layers
HEADS = 4                       # attention heads in the Set Transformer
NUM_SAB = 1                     # Set Attention Blocks before pooling
FF_MULT = 2                     # feed-forward width inside attention blocks, times DIM
DROPOUT = 0.1

# ----------------------------------------------------------------------------- training
EPOCHS = 300                    # upper limit only: early stopping usually ends training sooner
STEPS_PER_EPOCH = 10            # model updates per epoch; each hides and asks 1/STEPS of the training pairs
LR = 3e-3
WEIGHT_DECAY = 1e-3
GRAD_CLIP = 5.0
NEGATIVES_PER_POSITIVE = 5      # random negatives per asked positive during training
NEGATIVES_ALL_DRUGS = 0.25      # share of those drawn from all drugs; the rest from drugs with a training pair

# ----------------------------------------------------------------------------- follow-up options (all off by default)
FAILED_LOSS_MULTIPLIER = 1.0    # multiplies the loss weight of failed pairs (graph weights are unchanged)
RANK_LOSS_SHARE = 0.0           # 0 = pair loss only. 0.5 = half pair loss, half sampled softmax: each approved
                                # drug must outrank RANK_CANDIDATES other drugs for its disease
RANK_CANDIDATES = 64            # of these, up to:
RANK_POPULAR = 16               #   the drugs with the most training approvals
RANK_RELATED = 16               #   drugs with a training approval for a parent, child or sibling disease
                                # and the rest drawn from all drugs. Recorded approvals and safety stops of the
                                # disease are never candidates; known failures may be.
BYPASS_SINGLE_DRUG = False      # True: a one-drug regimen is its R-GCN embedding (no Set Transformer)

# ----------------------------------------------------------------------------- validation
VAL_EVERY = 5                   # validate every n epochs (and at the last epoch)
RANK_DISEASES = 500             # at most this many diseases ranked per validation (0 = all)

# ----------------------------------------------------------------------------- best model and early stopping
SELECT_METRIC = "combined"      # picks best.pt and drives early stopping, on the main disease group:
                                # combined (average of AUPRC and hits@100), auprc, auroc, mrr, hits@10,
                                # hits@50, hits@100, median_rank
MIN_EPOCHS = 50                 # never stop early before this epoch
PATIENCE = 10                   # stop after this many validations in a row without a real gain ...
MIN_DELTA = 0.002               # ... of at least this much (best.pt is still saved on any gain)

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
