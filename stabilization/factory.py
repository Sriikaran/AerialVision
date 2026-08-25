"""
Factory for building a TemporalStabilizer from a YAML config file.
"""

import os
import yaml

from stabilization.context import TemporalStabilizer
from stabilization.no_smoothing import NoSmoothing
from stabilization.ema_stabilizer import EMAStabilizer
from stabilization.kalman_ema_stabilizer import KalmanEMAStabilizer
from stabilization.one_euro_stabilizer import OneEuroStabilizer

_STRATEGY_MAP = {
    "no_smoothing": NoSmoothing,
    "ema":          EMAStabilizer,
    "kalman_ema":   KalmanEMAStabilizer,
    "one_euro":     OneEuroStabilizer,
}


def _resolve_config_path(config_ref: str) -> str:
    """
    Resolve a config reference to an absolute YAML path.

    Accepts:
        - Named preset: 'production', 'research', 'benchmark', 'realtime', 'optimized'
        - Relative path: 'stabilization/temporal_stabilization.yaml'
        - Absolute path: 'C:/...'
    """
    # Check if it's a named preset (no path separator, no .yaml)
    _here = os.path.dirname(os.path.abspath(__file__))
    _configs_dir = os.path.join(_here, "configs")

    if not os.path.sep in config_ref and not config_ref.endswith(".yaml"):
        named = os.path.join(_configs_dir, f"{config_ref}.yaml")
        if os.path.exists(named):
            return named
        raise FileNotFoundError(
            f"Named config '{config_ref}' not found in {_configs_dir}. "
            f"Available: production, research, benchmark, realtime, optimized"
        )

    if os.path.isabs(config_ref):
        return config_ref

    return config_ref   # caller's CWD-relative path


def build_stabilizer(config_path: str) -> TemporalStabilizer:
    """
    Load a YAML config and return a configured TemporalStabilizer.

    Args:
        config_path: Path to temporal_stabilization.yaml

    Returns:
        TemporalStabilizer instance ready for .update() calls.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If STRATEGY is not a recognized key.
    """
    config_path = _resolve_config_path(config_path)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Stabilization config not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    enabled = config.get("ENABLE_TEMPORAL_STABILIZATION", True)
    strategy_name = config.get("STRATEGY", "kalman_ema").lower()

    if strategy_name not in _STRATEGY_MAP:
        raise ValueError(
            f"Unknown STRATEGY '{strategy_name}'. "
            f"Choose from: {list(_STRATEGY_MAP.keys())}"
        )

    strategy_cls = _STRATEGY_MAP[strategy_name]

    # NoSmoothing takes no config args
    if strategy_cls is NoSmoothing:
        strategy = NoSmoothing()
    else:
        strategy = strategy_cls(config)

    stabilizer = TemporalStabilizer(strategy=strategy, enabled=enabled)
    print(f"[Stabilizer] Loaded: {stabilizer} from {config_path}")
    return stabilizer


def build_stabilizer_by_name(strategy_name: str, config: dict) -> TemporalStabilizer:
    """
    Build a stabilizer directly from a strategy name + config dict.
    Useful for ablation scripts that iterate over strategy names.

    Args:
        strategy_name: One of 'no_smoothing', 'ema', 'kalman_ema', 'one_euro'
        config:        Config dict (same keys as YAML)

    Returns:
        TemporalStabilizer instance.
    """
    name = strategy_name.lower()
    if name not in _STRATEGY_MAP:
        raise ValueError(f"Unknown strategy '{name}'. Choose from: {list(_STRATEGY_MAP.keys())}")

    cls = _STRATEGY_MAP[name]
    strategy = cls() if cls is NoSmoothing else cls(config)
    return TemporalStabilizer(strategy=strategy, enabled=True)


AVAILABLE_STRATEGIES = list(_STRATEGY_MAP.keys())
