"""Pretrain GraphTransformerJoint on synthetic data with a KNOWN covariance.

We generate return windows from a smoothly time-varying ground-truth covariance
(see ``artic_lake.data.synthetic``) and supervise the model with the *true*
correlation / volatility — no Hayashi-Yoshida estimation needed, since we know
exactly how the data evolves. The model learns the X -> (corr, vol) mapping on a
clean signal, then the checkpoint can warm-start the real run:

    # 1. Pretrain (defaults match a DEFAULT_N_LEVEL=10 real run: n_features=42)
    python scripts/pretrain_synthetic.py --epochs 20 --out checkpoints/pretrained.pt

    # 2. Fine-tune on real Arrow data, starting from the pretrained weights
    python scripts/train.py --model GraphTransformerJoint \
        --checkpoint_path checkpoints/pretrained.pt ...

IMPORTANT: the pretrain architecture flags (--n_levels/--n_features, --n_metals,
--n_tenors, --d_model, --n_head, --l_max) must match the real ``train.py`` run so
the state_dict loads. ``window_size`` may differ (it does not change any
parameter shape).
"""

import argparse
import logging
from pathlib import Path

import torch

from artic_lake.data import OUTRIGHT_ASSETS
from artic_lake.data.synthetic import create_synthetic_dataloaders
from artic_lake.models import GraphTransformerJoint
from artic_lake.training import Trainer
from artic_lake.training.losses import (
    WeightedSumLoss, FullCovGMVLoss, FisherZHuberLoss, EigenvalueBarrierLoss,
    VolAuxLoss, QLikeLoss, LogHuberLoss,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_criterion(args):
    """Same default multi-loss recipe as scripts/train.py (joint corr + vol)."""
    specs = [
        ("FullCovGMV", FullCovGMVLoss(eps=1e-4, scale_by_n=True), 50.0),
        ("FisherZHuber", FisherZHuberLoss(delta=1.0), 10.0),
        ("EigenvalueBarrier", EigenvalueBarrierLoss(tau=0.3), 10.0),
        ("VolQLike", VolAuxLoss(inner_loss=QLikeLoss(eps=1e-8)), 1.0),
        ("LogHuberLoss", VolAuxLoss(inner_loss=LogHuberLoss()), 5.0),
    ]
    return WeightedSumLoss(specs)


def main(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    n_features = 6 + 4 * (args.n_levels - 1)
    n_assets = len(OUTRIGHT_ASSETS)
    if args.n_metals * args.n_tenors != n_assets:
        raise ValueError(
            f"n_metals*n_tenors ({args.n_metals}*{args.n_tenors}) != n_assets ({n_assets})"
        )

    logger.info(
        f"Synthetic pretraining: n_features={n_features} (n_levels={args.n_levels}), "
        f"window_size={args.window_size}, n_assets={n_assets}"
    )

    train_loader, val_loader = create_synthetic_dataloaders(
        n_features=n_features,
        window_size=args.window_size,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch_size,
        seed=args.seed,
        obs_noise=args.obs_noise,
    )

    model = GraphTransformerJoint(
        n_metals=args.n_metals,
        n_tenors=args.n_tenors,
        window_size=args.window_size,
        d_model=args.d_model,
        n_head=args.n_head,
        l_max=args.l_max,
        n_features=n_features,
        device=device,
    )
    logger.info(f"Model: {model}")

    criterion = build_criterion(args)
    if hasattr(criterion, "set_model"):
        criterion.set_model(model)

    train_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
    }
    model_params = {
        "model": "GraphTransformerJoint",
        "window_size": args.window_size,
        "stride": 0,
        "batch_size": args.batch_size,
        "n_assets": n_assets,
        "n_metals": args.n_metals,
        "n_tenors": args.n_tenors,
        "bar_size": "synthetic",
        "target_size": 0,
        "loss": "pretrain_synthetic",
    }

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=val_loader,
        n_assets=n_assets,
        config=train_config,
        model_params=model_params,
        use_wandb=args.wandb,
        device=device,
        checkpoint_dir=Path(args.out).parent if args.out else None,
        criterion=criterion,
    )

    logger.info("Starting synthetic pretraining...")
    results = trainer.train(epochs=args.epochs)
    logger.info(f"Pretraining complete. Best val loss: {results['best_loss']:.4f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(),
                    "model_config": model.get_config()}, out_path)
        logger.info(f"Saved pretrained weights to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain GraphTransformerJoint on synthetic data")
    # Architecture (must match the downstream real train.py run)
    parser.add_argument("--n_levels", type=int, default=10,
                        help="Order-book levels; n_features = 6 + 4*(n_levels-1). Default 10 -> 42.")
    parser.add_argument("--n_metals", type=int, default=5)
    parser.add_argument("--n_tenors", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--l_max", type=int, default=60)
    parser.add_argument("--window_size", type=int, default=256)
    # Synthetic data volume / noise
    parser.add_argument("--n_train", type=int, default=2048)
    parser.add_argument("--n_val", type=int, default=256)
    parser.add_argument("--obs_noise", type=float, default=0.05,
                        help="Input observation noise as a fraction of return std.")
    # Optimisation
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    # Output
    parser.add_argument("--out", type=str, default="checkpoints/pretrained_synthetic.pt",
                        help="Path to save the pretrained state_dict.")
    parser.add_argument("--wandb", action="store_true", default=False)

    args = parser.parse_args()
    main(args)
