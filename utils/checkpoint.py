"""
Checkpoint system for Federated Learning experiments.
Saves full algorithm state after every N rounds so training can resume
after power cuts, crashes, or interruptions.

Uses atomic writes (write to temp file, then rename) to prevent
corrupted checkpoints if power dies mid-save.
"""

import os
import copy
import json
import torch
import tempfile
import shutil


class CheckpointManager:
    """
    Manages saving and loading checkpoints for FL experiments.
    
    What gets saved:
    - Global model state_dict
    - Algorithm-specific state (control variates, momentum, error buffers, etc.)
    - Metrics tracker history (so plots continue seamlessly)
    - Current learning rate
    - Current round number
    - RNG states (so client sampling is reproducible even after resume)
    
    Checkpoints are saved atomically: we write to a temp file first,
    then rename. This way if power dies during save, the old checkpoint
    is still intact.
    """

    def __init__(self, checkpoint_dir, exp_name, save_every=5):
        """
        Args:
            checkpoint_dir: Directory to store checkpoints
            exp_name: Experiment name (used as filename prefix)
            save_every: Save checkpoint every N rounds
        """
        self.checkpoint_dir = checkpoint_dir
        self.exp_name = exp_name
        self.save_every = save_every
        os.makedirs(checkpoint_dir, exist_ok=True)

        # We keep 2 checkpoints: latest and previous (backup)
        self.latest_path = os.path.join(checkpoint_dir, f"{exp_name}_latest.pt")
        self.backup_path = os.path.join(checkpoint_dir, f"{exp_name}_backup.pt")

    def should_save(self, round_num):
        """Check if we should save at this round."""
        return round_num % self.save_every == 0

    def save(self, round_num, algorithm, tracker, config):
        """
        Save full experiment state to disk.
        Uses atomic write: temp file then rename.
        """
        # Build checkpoint dict
        checkpoint = {
            "round_num": round_num,
            "config": {k: v for k, v in config.items()
                       if isinstance(v, (int, float, str, bool, list))},

            # Global model
            "global_model_state": copy.deepcopy(
                algorithm.global_model.state_dict()
            ),

            # Current learning rate
            "current_lr": algorithm.current_lr,

            # Metrics history
            "tracker_history": tracker.history,
            "tracker_cumulative_comm": tracker.cumulative_comm,
            "tracker_best_accuracy": tracker.best_accuracy,
            "tracker_best_round": tracker.best_round,

            # RNG states for reproducibility
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": torch.tensor(0),  # placeholder, handled below
        }

        # Save numpy RNG state separately (it's a tuple, not tensor)
        import numpy as np
        numpy_state = np.random.get_state()

        # Algorithm-specific state
        algo_state = _extract_algorithm_state(algorithm)
        checkpoint["algorithm_state"] = algo_state

        # Atomic write: write to temp, then rename
        # Move old latest to backup first
        if os.path.exists(self.latest_path):
            shutil.copy2(self.latest_path, self.backup_path)

        # Write to temp file in same directory (same filesystem for atomic rename)
        fd, tmp_path = tempfile.mkstemp(
            dir=self.checkpoint_dir, suffix=".pt.tmp"
        )
        os.close(fd)

        try:
            save_data = {"checkpoint": checkpoint, "numpy_rng": numpy_state}
            torch.save(save_data, tmp_path)
            # Atomic rename
            os.replace(tmp_path, self.latest_path)
        except Exception:
            # Clean up temp file if save failed
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        size_mb = os.path.getsize(self.latest_path) / (1024 * 1024)
        print(f"  💾 Checkpoint saved: round {round_num} ({size_mb:.1f} MB)")

    def load(self):
        """
        Load the latest checkpoint. Falls back to backup if latest is corrupted.
        
        Returns:
            checkpoint dict, or None if no checkpoint exists
        """
        for path, label in [(self.latest_path, "latest"),
                            (self.backup_path, "backup")]:
            if not os.path.exists(path):
                continue
            try:
                save_data = torch.load(path, map_location="cpu",
                                        weights_only=False)
                checkpoint = save_data["checkpoint"]
                numpy_state = save_data["numpy_rng"]

                # Restore numpy RNG
                import numpy as np
                np.random.set_state(numpy_state)

                # Restore torch RNG
                torch.set_rng_state(checkpoint["torch_rng_state"])

                print(f"  ✅ Resumed from {label} checkpoint: "
                      f"round {checkpoint['round_num']}")
                return checkpoint

            except Exception as e:
                print(f"  ⚠️  {label} checkpoint corrupted ({e}), "
                      f"trying next...")
                continue

        return None  # No valid checkpoint found

    def has_checkpoint(self):
        """Check if any checkpoint exists."""
        return (os.path.exists(self.latest_path) or
                os.path.exists(self.backup_path))

    def clean(self):
        """Remove all checkpoints for this experiment."""
        for path in [self.latest_path, self.backup_path]:
            if os.path.exists(path):
                os.remove(path)


def _extract_algorithm_state(algorithm):
    """
    Extract algorithm-specific state that needs to be checkpointed.
    Each algorithm has different internal state beyond the global model.
    """
    state = {"algorithm_type": type(algorithm).__name__}

    # SCAFFOLD family: control variates
    if hasattr(algorithm, "server_control"):
        state["server_control"] = {
            k: v.cpu().clone() for k, v in algorithm.server_control.items()
        }
    if hasattr(algorithm, "client_controls"):
        state["client_controls"] = {
            cid: {k: v.cpu().clone() for k, v in cvar.items()}
            for cid, cvar in algorithm.client_controls.items()
        }

    # Momentum buffer
    if hasattr(algorithm, "momentum_buffer"):
        state["momentum_buffer"] = {
            k: v.cpu().clone() for k, v in algorithm.momentum_buffer.items()
        }

    # Error feedback buffers (TopK-FedAvg and FedSCAGC)
    if hasattr(algorithm, "error_buffers"):
        state["error_buffers"] = {
            cid: {k: v.cpu().clone() for k, v in buf.items()}
            for cid, buf in algorithm.error_buffers.items()
        }

    # c_delta error feedback buffers (FedSCAGC)
    if hasattr(algorithm, "c_error_buffers"):
        state["c_error_buffers"] = {
            cid: {k: v.cpu().clone() for k, v in buf.items()}
            for cid, buf in algorithm.c_error_buffers.items()
        }

    # FedSCAGC-specific: divergence trackers and global direction
    if hasattr(algorithm, "client_divergences"):
        state["client_divergences"] = dict(algorithm.client_divergences)
    if hasattr(algorithm, "prev_global_direction"):
        if algorithm.prev_global_direction is not None:
            state["prev_global_direction"] = {
                k: v.cpu().clone()
                for k, v in algorithm.prev_global_direction.items()
            }
        else:
            state["prev_global_direction"] = None

    # Momentum step counter (bias correction)
    if hasattr(algorithm, "momentum_step"):
        state["momentum_step"] = algorithm.momentum_step

    return state


def restore_algorithm_state(algorithm, algo_state, device):
    """
    Restore algorithm-specific state from checkpoint.
    """
    def _to_device(state_dict):
        return {k: v.to(device) for k, v in state_dict.items()}

    if "server_control" in algo_state and hasattr(algorithm, "server_control"):
        algorithm.server_control = _to_device(algo_state["server_control"])

    if "client_controls" in algo_state and hasattr(algorithm, "client_controls"):
        algorithm.client_controls = {
            cid: _to_device(cvar)
            for cid, cvar in algo_state["client_controls"].items()
        }

    if "momentum_buffer" in algo_state and hasattr(algorithm, "momentum_buffer"):
        algorithm.momentum_buffer = _to_device(algo_state["momentum_buffer"])

    if "error_buffers" in algo_state and hasattr(algorithm, "error_buffers"):
        algorithm.error_buffers = {
            cid: _to_device(buf)
            for cid, buf in algo_state["error_buffers"].items()
        }

    if "c_error_buffers" in algo_state and hasattr(algorithm, "c_error_buffers"):
        algorithm.c_error_buffers = {
            cid: _to_device(buf)
            for cid, buf in algo_state["c_error_buffers"].items()
        }

    if "client_divergences" in algo_state and hasattr(algorithm, "client_divergences"):
        algorithm.client_divergences = algo_state["client_divergences"]

    if "prev_global_direction" in algo_state and hasattr(algorithm, "prev_global_direction"):
        pgd = algo_state["prev_global_direction"]
        algorithm.prev_global_direction = _to_device(pgd) if pgd else None

    if "momentum_step" in algo_state and hasattr(algorithm, "momentum_step"):
        algorithm.momentum_step = algo_state["momentum_step"]
