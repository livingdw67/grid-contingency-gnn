"""Training loop, prediction and validation scoring for the GNN."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from gridgnn.gnn import GNNConfig, GridGNN, GridTensors, build_model


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: GridGNN, gt: GridTensors, cases: np.ndarray, batch_size=256) -> np.ndarray:
    """Predicted post-contingency loading (%) [len(cases), n_branch]; nan where a branch is not scored."""
    model.eval()
    out = np.empty((len(cases), gt.nbr), np.float32)
    ct = torch.as_tensor(cases, device=gt.device)
    for i in range(0, len(cases), batch_size):
        idx = ct[i:i + batch_size]
        b = gt.batch(idx, graph=model.cfg.graph)
        d = model(b).reshape(len(idx), gt.nbr) * gt.y_sd
        post = gt.base[idx] + d
        post = torch.where(gt.scored[idx], post * 100, torch.full_like(post, float("nan")))
        out[i:i + len(idx)] = post.float().cpu().numpy()
    return out


def val_mae(model, gt, cases, true_post: np.ndarray) -> float:
    p = predict(model, gt, cases)
    m = ~np.isnan(true_post)
    return float(np.abs(p[m] - true_post[m]).mean())


def train(cfg: GNNConfig, gt: GridTensors, train_cases: np.ndarray, val_cases: np.ndarray,
          val_true: np.ndarray, trial=None, patience: int = 12, log=print, time_limit_s: float | None = None,
          select_best: bool = True):
    """Train with AdamW + one-cycle schedule; keep the epoch with the lowest validation MAE.

    `trial` (Optuna) gets the validation MAE each epoch and may prune. select_best=False keeps the final
    epoch instead (the lab's cross-validation, where validation cases are the scored ones).
    """
    set_seed(cfg.seed)
    model = build_model(cfg, gt).to(gt.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_cases) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch,
                                                pct_start=0.1)
    loss_fn = torch.nn.HuberLoss(delta=cfg.huber_delta, reduction="none")
    tc = torch.as_tensor(train_cases, device=gt.device)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)

    best, best_state, best_epoch, history = math.inf, None, -1, []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        perm = tc[torch.randperm(len(tc), generator=g).to(gt.device)]
        tot, n = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            b = gt.batch(perm[i:i + cfg.batch_size], graph=cfg.graph)
            pred = model(b)
            m = b["mask"]
            w = 1.0 + cfg.hot_weight * b["hot"][m].float()
            loss = (loss_fn(pred[m], b["y"][m] / gt.y_sd) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * b["B"]
            n += b["B"]
        v = val_mae(model, gt, val_cases, val_true)
        history.append({"epoch": epoch, "train_loss": tot / n, "val_mae": v, "seconds": time.time() - t0})
        if v < best:
            best, best_epoch = v, epoch
            if select_best:
                best_state = copy.deepcopy(model.state_dict())
        log(f"  epoch {epoch:3d}  train {tot / n:.5f}  val MAE {v:.3f}  best {best:.3f}@{best_epoch}  "
            f"{time.time() - t0:.0f}s")
        if trial is not None:
            trial.report(v, epoch)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if epoch - best_epoch >= patience:
            break
        if time_limit_s and time.time() - t0 > time_limit_s:
            break
    if select_best:
        model.load_state_dict(best_state)
    return model, {"best_val_mae": best, "best_epoch": best_epoch, "history": history,
                   "seconds": time.time() - t0}
