# Training Methodology (`train_all.py`, `training/`)

- **Optimizer & Schedule**: `AdamW` with weight decay, linear learning-rate warmup, and cosine decay (`build_warmup_cosine_scheduler`).
- **Stability Controls**: Fixed random seeds (`42`), gradient clipping (`max_norm=1.0`), finite-loss NaN guard (`check_loss_finite`), early stopping with overfitting detection (`EarlyStopping`), and gradient accumulation (`grad_accum_steps=2` for Decoder).
- **Hyperparameter Search**: Optuna TPE (`training/optimize_hyperparameters.py`) optimizing **validation loss only** (never test set).
- **Checkpoint Safety**: `train_all.py` backs up existing checkpoints to `checkpoints/archive/` and promotes a candidate only if it improves the target validation/test metric.
