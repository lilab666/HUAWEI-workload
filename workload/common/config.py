from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class FeatureRange:
    low: float
    high: float


FEATURE_NAMES: List[str] = [
    "cpu_freq",
    "gpu_freq",
    "ddr_freq",
    "soc_temp",
    "cache_hit",
    "cpu_util",
    "gpu_util",
]

# Five scene types with intentionally separated feature bands.
SCENE_NAMES: List[str] = ["scene1", "scene2", "scene3", "scene4", "scene5"]

SCENE_FEATURE_RANGES: Dict[str, Dict[str, FeatureRange]] = {
    # CPU bound / high cache efficiency
    "scene1": {
        "cpu_freq": FeatureRange(2.6, 3.1),
        "gpu_freq": FeatureRange(0.7, 1.0),
        "ddr_freq": FeatureRange(1.2, 1.8),
        "soc_temp": FeatureRange(55.0, 70.0),
        "cache_hit": FeatureRange(0.92, 0.99),
        "cpu_util": FeatureRange(0.65, 0.95),
        "gpu_util": FeatureRange(0.25, 0.55),
    },
    # GPU bound / visual heavy
    "scene2": {
        "cpu_freq": FeatureRange(1.8, 2.4),
        "gpu_freq": FeatureRange(0.95, 1.25),
        "ddr_freq": FeatureRange(1.4, 2.0),
        "soc_temp": FeatureRange(52.0, 72.0),
        "cache_hit": FeatureRange(0.80, 0.92),
        "cpu_util": FeatureRange(0.35, 0.65),
        "gpu_util": FeatureRange(0.70, 0.95),
    },
    # Balanced gaming / mixed workloads
    "scene3": {
        "cpu_freq": FeatureRange(2.0, 2.6),
        "gpu_freq": FeatureRange(0.75, 1.05),
        "ddr_freq": FeatureRange(1.1, 1.7),
        "soc_temp": FeatureRange(48.0, 68.0),
        "cache_hit": FeatureRange(0.88, 0.96),
        "cpu_util": FeatureRange(0.50, 0.80),
        "gpu_util": FeatureRange(0.50, 0.80),
    },
    # Memory/bandwidth bound
    "scene4": {
        "cpu_freq": FeatureRange(1.6, 2.2),
        "gpu_freq": FeatureRange(0.55, 0.85),
        "ddr_freq": FeatureRange(1.6, 2.2),
        "soc_temp": FeatureRange(52.0, 75.0),
        "cache_hit": FeatureRange(0.55, 0.75),
        "cpu_util": FeatureRange(0.45, 0.70),
        "gpu_util": FeatureRange(0.35, 0.65),
    },
    # Thermally constrained / power save
    "scene5": {
        "cpu_freq": FeatureRange(1.2, 1.8),
        "gpu_freq": FeatureRange(0.45, 0.80),
        "ddr_freq": FeatureRange(1.0, 1.4),
        "soc_temp": FeatureRange(68.0, 85.0),
        "cache_hit": FeatureRange(0.75, 0.90),
        "cpu_util": FeatureRange(0.40, 0.65),
        "gpu_util": FeatureRange(0.40, 0.70),
    },
}


def _build_global_ranges() -> Dict[str, FeatureRange]:
    combined: Dict[str, FeatureRange] = {}
    for name in FEATURE_NAMES:
        lows = [ranges[name].low for ranges in SCENE_FEATURE_RANGES.values()]
        highs = [ranges[name].high for ranges in SCENE_FEATURE_RANGES.values()]
        combined[name] = FeatureRange(min(lows), max(highs))
    return combined


GLOBAL_FEATURE_RANGES: Dict[str, FeatureRange] = _build_global_ranges()

# Sliding window length for encoding; can be overridden via CLI/args.
DEFAULT_WINDOW_SIZE: int = 5

NUM_SCENES: int = len(SCENE_NAMES)

# Runtime selectable components
DEFAULT_ENCODER: str = "vrnn"  # future: "lstm", etc.
DEFAULT_MATCHER: str = "kmeans"  # options: "brute_force", "centroid", "kmeans"
DEFAULT_LOSS: str = "ce"  # options: "ce", "supcon", "hybrid"

# Metric-learning knobs
SUPCON_TEMPERATURE: float = 0.2
SUPCON_LAMBDA: float = 0.5  # weight for supcon when hybrid with CE

# Optional DeepCluster-style alternating KMeans pseudo-labeling
KMEANS_ALT_ENABLE: bool = False
KMEANS_ALT_PERIOD: int = 5  # recompute cluster pseudo labels every N epochs

# Frequency optimization defaults
DEFAULT_FREQ_OPT_METHOD: str = "bayes"  # options: "bayes", "grid"
DEFAULT_BO_SURROGATE: str = "gp_rbf"  # options: "gp_rbf"
DEFAULT_BO_ACQUISITION: str = "ei"  # options: "ei", "ucb"

FREQ_OPT_LEVEL_BINS: int = 8
FREQ_OPT_MAX_EVALS: int = 40
FREQ_OPT_INIT_POINTS: int = 10

FREQ_OPT_FPS_MARGIN: float = 0.0
FREQ_OPT_PENALTY_LAMBDA: float = 400.0

BO_EI_XI: float = 0.01
BO_UCB_KAPPA: float = 2.0
