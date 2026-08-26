"""Train the conditional flow """

import os, yaml, csv, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datetime import datetime
from tqdm import tqdm

from model.flow_module import ConditionalFlow, mmd_loss
from utils.tools import set_seed,load_model_from_run
from data.dataset import load_datasets
CFG = {
    "run_dir":               "./outputs_model/TCVAE_RUN_DIR",
    "dataset_train":         ["./data/ptbxl", "./data/ecgsyn"],
    "split_frac":            0.8,
    "label_dim":             6,                 # total label space size (shared across PTB-XL and MIT-BIH)
    "used_classes":          [0, 1, 2, 3, 4],   # PTB-XL diagnostic superclasses; class 5 (PVC) is MIT-BIH only
    "latent_dim":            8,
    "n_coupling":            5,
    "hidden":                128,
    "num_epochs":            40,
    "lr":                    1e-4,
    "batch_size_per_class":  64,
    "steps_per_epoch":       200,
    "edge_temp":             1.2,
    "w_mmd":                 1.0,
    "w_nll":                 0.005,
    "seed":                  42,
    "device":                "cuda",
    "output_dir":            "./outputs_flow",
    "log_every":             5,
}

# For MIT-BIH fine-tuning, update CFG as follows:
# "dataset_train": ["./data/mitbih"],
# "used_classes":  [0, 4, 5],  # NORM, LBBB/RBBB-{CD}, PVC
# "label_dim":     6,           # keep consistent with PTB-XL flow

# Note: if MIT-BIH beat classes are kept separate (not merged LBBB/RBBB->{CD}),
# fine-tuning from a PTB-XL flow is no longer appropriate. In that case, train the flow
# directly from the frozen β-TCVAE backbone without loading a pre-trained flow checkpoint.


@torch.no_grad()
def cache_posterior_z(model, dataset, used_classes, device, batch_size=512):
    loader     = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    z_by_class = {c: [] for c in used_classes}

    model.eval()
    for batch in tqdm(loader, desc="Caching posterior z", leave=False):
        x_sig = batch[0].to(device)
        x_lab = batch[1]

        z_mu, _, _ = model.encode(x_sig)
        z_mu_cpu   = z_mu.cpu()

        label_sum = x_lab.sum(dim=1)
        pure_mask = (label_sum == 1)      # for unambiguous class-conditional distribution estimation
        x_lab     = x_lab[pure_mask]
        z_mu_cpu  = z_mu_cpu[pure_mask]
        cls_idx   = x_lab.argmax(dim=1)

        for c in used_classes:
            mask = (cls_idx == c)
            if mask.any():
                z_by_class[c].append(z_mu_cpu[mask])

    z_by_class = {c: torch.cat(v, dim=0) for c, v in z_by_class.items() if v}
    for c in used_classes:
        print(f"  class {c}: {z_by_class.get(c, torch.empty(0)).shape[0]} samples cached")
    return z_by_class


def sample_batch(z_cache, used_classes, n_per_class, label_dim, device,
                 edge_temp: float = 1.0):
    eps_list, lab_list, z_list = [], [], []

    for c in used_classes:
        z_pool = z_cache[c]
        N      = z_pool.shape[0]

        z_mean = z_pool.mean(0)
        dists  = torch.norm(z_pool - z_mean, dim=1)

        if edge_temp <= 1.0:
            idx = torch.randint(0, N, (n_per_class,))
        else:
            dists_norm = (dists - dists.min()) / (dists.max() - dists.min() + 1e-8)
            weights    = (dists_norm * edge_temp).softmax(dim=0)
            idx        = torch.multinomial(weights, n_per_class, replacement=True)

        one_hot = torch.zeros(n_per_class, label_dim)
        one_hot[:, c] = 1.0

        eps_list.append(torch.randn(n_per_class, z_pool.shape[1]))
        lab_list.append(one_hot)
        z_list.append(z_pool[idx])

    eps    = torch.cat(eps_list, dim=0).to(device)
    labels = torch.cat(lab_list, dim=0).to(device)
    z_real = torch.cat(z_list,   dim=0).to(device)
    return eps, labels, z_real


def train_flow(cfg: dict):
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, global_norm, _ = load_model_from_run(cfg["run_dir"], device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("Backbone loaded and frozen.")

    train_dataset, _ = load_datasets(
        cfg["dataset_train"], use="train",
        split_frac=cfg["split_frac"], label_use="yes", transform=global_norm,
    )
    print(f"Train dataset: {len(train_dataset)} samples")
    z_cache = cache_posterior_z(
        model, train_dataset,
        used_classes=cfg["used_classes"], device=device,
    )

    flow = ConditionalFlow(
        latent_dim=cfg["latent_dim"],
        label_dim =cfg["label_dim"],
        n_coupling=cfg["n_coupling"],
        hidden    =cfg["hidden"],
    ).to(device)
    print(f"Flow parameters: {sum(p.numel() for p in flow.parameters()):,}")

    optimizer = torch.optim.Adam(flow.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["num_epochs"], eta_min=cfg["lr"] * 0.1,
    )

    date_str = datetime.now().strftime("%m%d")
    run_name = (f"flow_mmd_nll_c{cfg['n_coupling']}_h{cfg['hidden']}"
                f"_ep{cfg['num_epochs']}_{date_str}")
    out_dir  = os.path.join(cfg["output_dir"], run_name)
    suffix   = 1
    while os.path.exists(out_dir):
        out_dir = os.path.join(cfg["output_dir"], f"{run_name}_{suffix}")
        suffix += 1
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output dir: {out_dir}")

    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.dump({k: str(v) if not isinstance(v, (int, float, str, list)) else v
                   for k, v in cfg.items()}, f)

    log_rows    = []
    best_loss   = float("inf")
    n_per_class = cfg["batch_size_per_class"]
    n_classes   = len(cfg["used_classes"])
    steps       = cfg["steps_per_epoch"]

    active = []
    if cfg["w_mmd"]    > 0: active.append(f"MMD(w={cfg['w_mmd']})")
    if cfg["w_nll"]    > 0: active.append(f"NLL(w={cfg['w_nll']})")
    print(f"\nStarting training: {cfg['num_epochs']} epochs × {steps} steps")
    print(f"Loss: {' + '.join(active)}\n")

    for epoch in range(cfg["num_epochs"]):
        flow.train()
        total = {"loss": 0., "mmd": 0., "nll": 0.}

        for _ in range(steps):
            eps, labels, z_real = sample_batch(
                z_cache, cfg["used_classes"],
                n_per_class, cfg["label_dim"], device,
                edge_temp=cfg["edge_temp"],
            )
            z_flow = flow(eps, labels)

            loss = torch.tensor(0.0, device=device)

            loss_mmd = torch.tensor(0.0, device=device)
            if cfg["w_mmd"] > 0:
                for i, c in enumerate(cfg["used_classes"]):
                    s, e = i * n_per_class, (i + 1) * n_per_class
                    loss_mmd = loss_mmd + mmd_loss(z_flow[s:e], z_real[s:e])
                loss_mmd = loss_mmd / n_classes
                loss     = loss + cfg["w_mmd"] * loss_mmd

            loss_nll = torch.tensor(0.0, device=device)
            if cfg["w_nll"] > 0:
                for i, c in enumerate(cfg["used_classes"]):
                    s, e   = i * n_per_class, (i + 1) * n_per_class
                    loss_nll = loss_nll + flow.cond_nll(z_real[s:e], labels[s:e])
                loss_nll = loss_nll / n_classes
                loss     = loss + cfg["w_nll"] * loss_nll

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
            optimizer.step()

            total["loss"]   += loss.item()
            total["mmd"]    += loss_mmd.item()
            total["nll"]    += loss_nll.item()


        scheduler.step()

        avg = {k: v / steps for k, v in total.items()}
        log_rows.append({"epoch": epoch + 1, **avg,
                         "lr": optimizer.param_groups[0]["lr"]})

        if avg["loss"] < best_loss:
            best_loss = avg["loss"]
            torch.save(flow.state_dict(), os.path.join(out_dir, "flow_best.pt"))

        if (epoch + 1) % 20 == 0:
            torch.save(flow.state_dict(),
                       os.path.join(out_dir, f"flow_ep{epoch+1}.pt"))

        if (epoch + 1) % cfg["log_every"] == 0:
            print(f"Epoch {epoch+1:>3}/{cfg['num_epochs']} "
                  f"| loss {avg['loss']:.4f} "
                  f"| mmd {avg['mmd']:.4f} "
                  f"| nll {avg['nll']:.4f} "
                  f"| lr {optimizer.param_groups[0]['lr']:.2e}")

    torch.save(flow.state_dict(), os.path.join(out_dir, "flow_final.pt"))
    log_path = os.path.join(out_dir, "flow_train_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoints saved to: {out_dir}")
    return out_dir, flow


if __name__ == "__main__":
    out_dir, flow = train_flow(CFG)