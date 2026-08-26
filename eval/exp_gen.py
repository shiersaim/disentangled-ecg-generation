import torch
import os, re, time
from torch.utils.data import DataLoader, Subset
import numpy as np
import pandas as pd
import torch.nn.functional as F
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
import seaborn as sns
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from joblib import dump, load
import math
import json
from utils.tools import set_seed,signal_smooth

def generate_onehot_labels(num_samples, label_class, label_idx=None):
    """Generate one-hot label tensors.

    Args:
        num_samples: number of samples per class
        label_class: total number of classes
        label_idx: if provided, generate one class; otherwise generate all classes

    Returns:
        torch.FloatTensor of shape [num_samples, label_class] or [num_samples*label_class, label_class]
    """
    if label_idx is not None:
        label_indices = torch.full((num_samples,), label_idx, dtype=torch.long)
        labels = F.one_hot(label_indices, num_classes=label_class).float()
        return labels
    else:
        all_labels = []
        for i in range(label_class):
            label_indices = torch.full((num_samples,), i, dtype=torch.long)
            labels = F.one_hot(label_indices, num_classes=label_class).float()
            all_labels.append(labels)
        all_labels = torch.cat(all_labels, dim=0)
        return all_labels


class Exp_real:
    def __init__(self, tcvae, flow, dataset, label_class=6, num_perclass=500, root_dir="../results",
                 save_dir="../results", device=None):
        """Evaluation helper that caches real/fake samples and provides visualization.

        Args:
            tcvae: conditional VAE model instance
            flow: flow module (optional, required for flow mode)
            dataset: dataset used for building real stats
            label_class: number of classes
            num_perclass: default samples per class for generation
            root_dir: root directory for shared artifacts
            save_dir: directory for outputs specific to this experiment
            device: torch device
        """
        self.tcvae = tcvae
        self.flow = flow
        self.device = device if device is not None else torch.device("cpu")
        self.dataset = dataset
        self.label_class = label_class
        self.num_perclass = num_perclass
        self.root_dir = root_dir
        os.makedirs(root_dir, exist_ok=True)
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.fake_cache = {}
        self.real_cache = {}

        self.real_stats = self._build_real_dataset()
        self.svm_fake_test_path = self._train_and_save_real_svm()
        self.class_prior = None

    def _cache_key(self, mode, num_samples):
        return f"{mode}_N{num_samples}"

    def _load_class_conditional_prior(self):
        if hasattr(self, "class_prior") and self.class_prior is not None:
            return
        prior_path = os.path.join(self.root_dir, "class_conditional_prior.npz")
        data = np.load(prior_path, allow_pickle=True)
        self.class_prior = {"mu": data["mu"].item(), "var": data["var"].item()}

    def _build_real_dataset(self):
        loader = DataLoader(self.dataset, batch_size=512, shuffle=False)
        x_list, y_list = [], []
        mu_list, logvar_list, z_list = [], [], []
        self.tcvae.eval()
        with torch.no_grad():
            for x, y, _, _ in loader:
                x = x.to(self.device).float()
                y = y.to(self.device)
                mu, logvar, z = self.tcvae.get_latent(x, label=y)
                x_list.append(x.cpu())
                y_list.append(y.cpu())
                mu_list.append(mu.cpu())
                logvar_list.append(logvar.cpu())
                z_list.append(z.cpu())
        real_signals = torch.cat(x_list, dim=0)
        real_labels = torch.cat(y_list, dim=0)
        mu_all = torch.cat(mu_list, dim=0)
        logvar_all = torch.cat(logvar_list, dim=0)
        z_all = torch.cat(z_list, dim=0)
        return {"signals": real_signals, "labels": real_labels, "z": z_all, "mu": mu_all, "logvar": logvar_all}

    def get_real_cached(self, num_perclass=None, seed=42):
        if num_perclass is None:
            num_perclass = self.num_perclass
        key = f"real_perclass{num_perclass}_seed{seed}"
        if key in self.real_cache:
            return self.real_cache[key]
        set_seed(seed)

        real_signals = self.real_stats["signals"]
        real_labels = self.real_stats["labels"]
        z_labels = self.real_stats["z"]

        if real_labels.ndim > 1 and real_labels.size(1) > 0:
            Y_all = real_labels.argmax(axis=1)
        else:
            Y_all = real_labels.cpu().numpy()

        if np.all(Y_all.cpu().numpy() == 0):
            print("Warning: detected all-zero real_labels; treating as unlabeled data and returning sampled X_real")
            X_all = real_signals.view(real_signals.size(0), -1).numpy()
            Z_all = z_labels.view(z_labels.size(0), -1).numpy()
            n = min(len(X_all), num_perclass)
            sel = np.random.choice(len(X_all), n, replace=False)
            out = {"X_real": X_all[sel], "Y_real": np.zeros(n), "by_class": {0: X_all[sel]}, "by_class_z": {0: Z_all[sel]}}
            self.real_cache[key] = out
            return out

        X_all = real_signals.view(real_signals.size(0), -1).numpy()
        Z_all = z_labels.view(real_signals.size(0), -1).numpy()
        X_real_list = []
        Y_real_list = []
        x_by_class, z_by_class = {}, {}

        for k in range(self.label_class):
            idx = np.where(Y_all == k)[0]
            if len(idx) == 0:
                print(f"Warning: no real samples for label {k}")
                continue
            n_k = min(len(idx), self.num_perclass)
            sel = np.random.choice(idx, n_k, replace=False)
            Xk = X_all[sel]
            x_by_class[k] = Xk
            z_by_class[k] = Z_all[sel]
            X_real_list.append(Xk)
            Y_real_list.append(np.full(n_k, k))
        X_real = np.concatenate(X_real_list, axis=0)
        Y_real = np.concatenate(Y_real_list, axis=0)
        out = {"X_real": X_real, "Y_real": Y_real, "by_class": x_by_class, "by_class_z": z_by_class}
        self.real_cache[key] = out
        return out

    def get_fake_cached(self, mode="prior", num_perclass=None, seed=42):
        """Cached generation: produce `num_perclass` fakes per class.

        Returns a dict with `X_fake`, `Y_fake`, and `by_class`.
        """
        if num_perclass is None:
            num_perclass = self.num_perclass
        key = f"fake_{mode}_perclass{num_perclass}_seed{seed}"
        if key in self.fake_cache:
            return self.fake_cache[key]
        set_seed(seed)
        self.tcvae.eval()
        X_fake_all = []
        Y_fake_all = []
        by_class = {}
        latent_dim = self.real_stats["mu"].shape[1]
        for label_idx in range(self.label_class):
            y = generate_onehot_labels(num_samples=self.num_perclass, label_class=self.label_class, label_idx=label_idx).to(self.device)
            if mode == "prior":
                z = torch.randn(self.num_perclass, latent_dim, device=self.device)
            elif mode == "flow":
                if self.flow is None:
                    raise ValueError("flow mode requires flow module to be provided")
                eps = torch.randn(self.num_perclass, latent_dim, device=self.device)
                with torch.no_grad():
                    z = self.flow(eps, y)
            elif mode == "posterior_noy":
                mu = self.real_stats["mu"]
                logvar = self.real_stats["logvar"]
                idx = torch.randint(0, len(mu), (self.num_perclass,))
                mu_sel = mu[idx].to(self.device)
                logvar_sel = logvar[idx].to(self.device)
                std = torch.exp(0.5 * logvar_sel)
                z = mu_sel + std * torch.randn_like(std)
            elif mode == "posterior":
                Y_all = self.real_stats["labels"].argmax(dim=1)
                class_idx = (Y_all == label_idx).nonzero(as_tuple=True)[0]
                if len(class_idx) == 0:
                    continue
                sel = class_idx[torch.randint(0, len(class_idx), (self.num_perclass,))]
                mu_sel = self.real_stats["mu"][sel].to(self.device)
                logvar_sel = self.real_stats["logvar"][sel].to(self.device)
                std = torch.exp(0.5 * logvar_sel)
                z = mu_sel + std * torch.randn_like(std)
            elif mode == "agg_posterior":
                Y_all = self.real_stats["labels"].argmax(dim=1)
                class_idx = (Y_all == label_idx).nonzero(as_tuple=True)[0]
                if len(class_idx) == 0:
                    continue
                sel = class_idx[torch.randint(0, len(class_idx), (self.num_perclass,))]
                z = self.real_stats["mu"][sel].to(self.device)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            with torch.no_grad():
                fake = self.tcvae.decode(z)
                by_class[label_idx] = fake.squeeze(1).cpu().numpy()
            X_fake_all.append(fake.squeeze(1).cpu().numpy())
            Y_fake_all.append(np.full(self.num_perclass, label_idx))
        X_fake = np.concatenate(X_fake_all, axis=0)
        Y_fake = np.concatenate(Y_fake_all, axis=0)
        out = {"X_fake": X_fake, "Y_fake": Y_fake, "by_class": by_class}
        self.fake_cache[key] = out
        return out

    @torch.no_grad()
    def viz_gen_all(self, modes=("prior", "flow"), num=5, label_mapping={"Norm": 0, "STTC": 1, "MI": 2, "HYP": 3}):
        self.tcvae.eval()
        real_pack = self.get_real_cached()
        fake_pack1 = self.get_fake_cached(modes[0], self.num_perclass)
        fake_pack2 = self.get_fake_cached(modes[1], self.num_perclass)

        K = self.label_class - 1
        inv_label_map = {v: k for k, v in label_mapping.items()}
        n_cols = K
        n_rows = len(modes)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

        idx = torch.randint(0, len(real_pack), (num,))

        for label_idx in range(K):
            if label_idx not in real_pack["by_class"]:
                for r in range(n_rows):
                    axes[r, label_idx].axis("off")
                continue
            Xr = real_pack["by_class"][label_idx][idx]
            Xf1 = fake_pack1["by_class"][label_idx][idx]
            Xf2 = fake_pack2["by_class"][label_idx][idx]

            name = inv_label_map.get(label_idx, label_idx)
            ax = axes[0, label_idx]
            for i in range(num):
                ax.plot(Xr[i], color='blue', alpha=0.4)
                ax.plot(Xf1[i], color='red', alpha=0.4)
            ax.set_title(f"Class {name} - Real vs Fake")
            ax.set_xlim(0, Xr.shape[1])

            ax = axes[1, label_idx]
            for i in range(num):
                ax.plot(Xr[i], color='blue', alpha=0.4)
                ax.plot(Xf2[i], color='orange', alpha=0.4)
            ax.set_title(f"Class {name} - Real vs Fake")
            ax.set_xlim(0, Xr.shape[1])
        plt.tight_layout()

        save_path = os.path.join(self.save_dir, f"gen_{modes[0]}+{modes[1]}.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        plt.show()

    @torch.no_grad()
    def viz_signal_all_modes(self, modes=("posterior", "agg_posterior", "prior")):
        """Global PCA comparison of Real vs Fake across sampling modes.

        Uses the same PCA basis (fitted on a subset of real signals) and projects
        fake samples from different modes for easy comparison.
        """
        self.tcvae.eval()
        real_pack = self.get_real_cached()
        X_real = real_pack["X_real"]
        Xr = X_real[:2500]
        pca = PCA(n_components=2).fit(Xr)
        real_2d = pca.transform(Xr)

        mode_title_map = {"posterior": "Posterior Sampling", "agg_posterior": "Agg. Posterior Sampling", "prior": "Prior Sampling"}
        titles = [mode_title_map.get(m, m) for m in modes]
        save_name = "PCA_signal_" + "_".join(modes) + ".png"

        n_modes = len(modes)
        fig, axes = plt.subplots(1, n_modes, figsize=(6 * n_modes, 5), squeeze=False)
        axes = axes.flatten()

        for i, ax in enumerate(axes):
            fake_pack = self.get_fake_cached(modes[i], self.num_perclass)
            X_fake = fake_pack["X_fake"]
            Xf = X_fake[:2500]

            real_2d = pca.transform(Xr)
            fake_2d = pca.transform(Xf)

            if i == 0:
                ax.scatter(real_2d[:, 0], real_2d[:, 1], color="steelblue", s=10, label="Real")
                ax.scatter(fake_2d[:, 0], fake_2d[:, 1], color="orange", s=10, alpha=0.2, label="Fake")
                ax.legend(loc="lower right", fontsize=16, markerscale=2)
                xlim = axes[0].get_xlim()
                ylim = axes[0].get_ylim()
            if i == 1:
                ax.scatter(real_2d[:, 0], real_2d[:, 1], color="steelblue", s=10, label="Real")
                ax.scatter(fake_2d[:, 0], fake_2d[:, 1], color="orange", s=10, alpha=0.2, label="Fake")
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)

            ax.legend(loc="lower right", fontsize=16, markerscale=2)
            ax.set_title(titles[i], fontsize=18)
            ax.tick_params(labelsize=14)

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300)
        plt.show()
        plt.close()
        print(f"Global PCA (all modes) saved to: {save_path}")

    @torch.no_grad()
    def viz_signal_class(self, modes=("posterior", "agg_posterior", "prior"), keep_label=None, label_mapping={"Norm": 0, "STTC": 1, "MI": 2, "HYP": 3}, colors1=None, colors2=None):
        """Class-wise PCA visualization across modes.

        - rows correspond to modes
        - columns correspond to selected labels
        """
        self.tcvae.eval()
        real_pack = self.get_real_cached()
        fake_pack1 = self.get_fake_cached(modes[0])
        fake_pack2 = self.get_fake_cached(modes[1])

        inv_label_map = {v: k for k, v in label_mapping.items()}
        all_labels = sorted(real_pack["by_class"].keys())
        labels = [lb for lb in keep_label if lb in all_labels]
        K = len(labels)

        assert len(colors1) >= K and len(colors2) >= K, "colors length must >= number of labels"

        fig, axes = plt.subplots(len(modes), K, figsize=(4.5 * K, 4.5 * len(modes)), squeeze=False)

        for col, label in enumerate(labels):
            X_real = real_pack["by_class"][label]
            pca = PCA(2).fit(X_real)
            Xr = pca.transform(X_real)

            ax0 = axes[0][col]
            ax1 = axes[1][col]

            Xf1 = fake_pack1["by_class"].get(label, None)
            Xf1 = pca.transform(Xf1)
            ax0.scatter(Xr[:, 0], Xr[:, 1], s=30, marker='o', color=colors1[col], alpha=0.5, label="Real")
            ax0.scatter(Xf1[:, 0], Xf1[:, 1], s=30, marker='x', color=colors2[col], linewidths=1.8, label="Fake")
            ax0.tick_params(labelsize=9)

            name = inv_label_map.get(label, label)
            ax0.set_title(f"label={name}", fontsize=12)

            xlim, ylim = ax0.get_xlim(), ax0.get_ylim()

            Xf2 = fake_pack2["by_class"].get(label, None)
            Xf2 = pca.transform(Xf2)
            ax1.scatter(Xf2[:, 0], Xf2[:, 1], s=30, marker='x', color=colors2[col], linewidths=1.8, label="Fake")
            ax1.scatter(Xr[:, 0], Xr[:, 1], s=30, marker='o', color=colors1[col], alpha=0.5, label="Real")
            ax1.set_xlim(xlim)
            ax1.set_ylim(ylim)
            ax1.set_title(f"label={name}", fontsize=12)
            ax1.tick_params(labelsize=9)

        plt.tight_layout()
        save = os.path.join(self.save_dir, f"PCA_prior_flow_label{labels}.png")
        plt.savefig(save, dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved:", save)

    @torch.no_grad()
    def viz_latent_class(self, mode="posterior"):
        """Each label has a PCA subplot: Real(label) vs Fake(label) latent."""
        self.tcvae.eval()

        real_pack = self.get_real_cached()
        fake_pack = self.get_fake_cached(mode, self.num_perclass)

        K = self.label_class
        n_cols = min(3, K)
        n_rows = math.ceil(K / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
        axes = axes.flatten()

        for label_idx in range(K):
            ax = axes[label_idx]

            if label_idx not in real_pack["by_class"]:
                ax.set_title(f"Label {label_idx} (no real)", fontsize=9)
                ax.axis("off")
                continue
            Zr = real_pack["by_class_z"][label_idx]

            Xf = torch.tensor(fake_pack["by_class"][label_idx], device=self.device, dtype=torch.float32)
            _, _, Zf = self.tcvae.encode(Xf.unsqueeze(-1))
            Zf = Zf.detach().cpu().numpy()

            X = np.concatenate([Zr, Zf], axis=0)
            pca = PCA(n_components=2)
            X2 = pca.fit_transform(X)
            Xr2 = X2[:len(Zr)]
            Xf2 = X2[len(Zr):]
            ax.scatter(Xr2[:, 0], Xr2[:, 1], s=10, alpha=0.6, label="Real")
            ax.scatter(Xf2[:, 0], Xf2[:, 1], s=10, alpha=0.6, label="Fake")
            ax.set_title(f"Label {label_idx}", fontsize=10)
            ax.tick_params(labelsize=8)

        axes[0].legend(fontsize=8)
        plt.tight_layout()

        save_path = os.path.join(self.save_dir, f"PCA_latent_{mode}.png")
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Class-wise PCA saved to: {save_path}")

    def _train_and_save_real_svm(self, force_retrain=False):
        """Train an SVM on all real data and save the model bundle."""
        save_path = os.path.join(self.root_dir, "real_svm.joblib")
        if os.path.exists(save_path) and not force_retrain:
            print(f"Real SVM already exists: {save_path}")
            return save_path
        print("Training real SVM classifier...")

        real_signals = self.real_stats["signals"]
        real_labels = self.real_stats["labels"]

        X_real = real_signals.view(real_signals.size(0), -1).numpy()
        if real_labels.ndim > 1:
            Y_real = real_labels.argmax(axis=1)
        else:
            Y_real = real_labels.numpy()

        svm = SVC(kernel="rbf", class_weight="balanced")
        svm.fit(X_real, Y_real)
        bundle = {"svm": svm, "meta": {"n_real": len(X_real), "feature_dim": X_real.shape[1], "kernel": "rbf", "time": time.strftime("%Y-%m-%d %H:%M:%S")}}
        save_path = os.path.join(self.root_dir, "real_svm.joblib")
        dump(bundle, save_path)
        print(f"Real SVM saved to: {save_path}")

        Y_pred = svm.predict(X_real)
        acc = accuracy_score(Y_real, Y_pred)
        cm = confusion_matrix(Y_real, Y_pred, labels=svm.classes_)
        report = classification_report(Y_real, Y_pred, labels=svm.classes_, digits=4)

        report_path = os.path.join(self.root_dir, "real_svm_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=== Real SVM Training Evaluation ===\n\n")
            f.write(f"Accuracy: {acc:.4f}\n\n")
            f.write("Classes used by SVM:\n")
            f.write(str(svm.classes_) + "\n\n")
            f.write("Confusion Matrix (rows=true, cols=pred):\n")
            f.write(np.array2string(cm))
            f.write("\n\n")
            f.write("Classification Report:\n")
            f.write(report)
        return save_path

    def fake_train(self, mode="posterior", num_perclass=None, seed=42):
        if num_perclass is None:
            num_perclass = self.num_perclass

        real_pack = self.get_real_cached(seed=seed)
        X_real = real_pack["X_real"]
        Y_real = real_pack["Y_real"]
        valid_labels = np.unique(Y_real)

        fake_data = self.get_fake_cached(mode=mode, num_perclass=num_perclass, seed=seed)
        X_fake = fake_data["X_fake"]
        Y_fake = fake_data["Y_fake"]
        Y_fake_idx = Y_fake
        mask = np.isin(Y_fake_idx, valid_labels)
        X_fake = X_fake[mask]
        Y_fake = Y_fake_idx[mask]

        bundle = load(self.svm_fake_test_path)
        svm_real = bundle["svm"]
        y_pred_fake = svm_real.predict(X_fake)
        fake_test_acc = accuracy_score(Y_fake, y_pred_fake)
        cm_fake_test = confusion_matrix(Y_fake, y_pred_fake, labels=svm_real.classes_)
        report_fake_test = classification_report(Y_fake, y_pred_fake, labels=svm_real.classes_, digits=4)

        svm2 = SVC(kernel="rbf")
        svm2.fit(X_fake, Y_fake)
        y_pred_fake_train = svm2.predict(X_fake)
        cm_fake_train = confusion_matrix(Y_fake, y_pred_fake_train)
        report_fake_train = classification_report(Y_fake, y_pred_fake_train, digits=4)

        y_pred_real = svm2.predict(X_real)
        fake_train_acc = accuracy_score(Y_real, y_pred_real)
        cm_fake_to_real = confusion_matrix(Y_real, y_pred_real)
        report_fake_to_real = classification_report(Y_real, y_pred_real, digits=4)

        save_path = os.path.join(self.save_dir, f"fake_eval_{mode}_n{num_perclass}_seed{seed}.txt")
        with open(save_path, "w", encoding="utf-8") as f:
            f.write("=== Fake Evaluation  ===\n\n")
            f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Num per class: {num_perclass}\n\n")
            f.write("=== [FAKE-Test] Real-SVM → Fake ===\n")
            f.write(f"Accuracy: {fake_test_acc:.4f}\n\n")
            f.write("Confusion Matrix (rows=fake label, cols=pred):\n")
            f.write(np.array2string(cm_fake_test))
            f.write("\n\nClassification Report:\n")
            f.write(report_fake_test)
            f.write("\n\n")
            f.write("=== [FAKE-Train] Fake-SVM → Fake ===\n\n")
            f.write("Confusion Matrix (rows=fake label, cols=pred):\n")
            f.write(np.array2string(cm_fake_train))
            f.write("\n\nClassification Report:\n")
            f.write(report_fake_train)
            f.write("\n\n")
            f.write("=== [FAKE-Train → Real] Fake-SVM → Real ===\n")
            f.write(f"Accuracy: {fake_train_acc:.4f}\n\n")
            f.write("Confusion Matrix (rows=real label, cols=pred):\n")
            f.write(np.array2string(cm_fake_to_real))
            f.write("\n\nClassification Report:\n")
            f.write(report_fake_to_real)

        print(f"Fake evaluation saved to: {save_path}")
        return fake_test_acc, fake_train_acc

    def viz_z_ablation(self, latent_range=np.linspace(-10, 10, 10), top_pairs=None, factors=None, latents=None):
        """Visualize single-dimension latent traversals across labels.

        Provide either `top_pairs` ([(factor, 'z3', R2), ...]) or `factors` + `latents`.
        """
        if top_pairs is not None:
            if len(top_pairs) != 2:
                raise ValueError("top_pairs must contain two (factor, latent, R2) entries")
            factors = [p[0] for p in top_pairs]
            latents = [int(re.search(r'\d+', p[1]).group()) for p in top_pairs]
        elif factors is not None and latents is not None:
            if not len(factors) == len(latents):
                raise ValueError("factors and latents must have equal length")
        else:
            raise ValueError("must provide top_pairs or factors+latents")

        self.tcvae.eval()
        num_classes = self.label_class
        all_data = []
        for label_idx in range(num_classes):
            label = torch.zeros(num_classes)
            label[label_idx] = 1.0
            label = label.float()
            for dim in latents:
                for value in latent_range:
                    z = np.zeros(self.tcvae.decoder.latent_dim)
                    z[dim] = value
                    z = torch.tensor(z, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        decoded = self.tcvae.decode(z, label.unsqueeze(0))
                    decoded = signal_smooth(decoded.cpu().detach().numpy().reshape(-1))
                    for t, val in enumerate(decoded):
                        all_data.append({"Dimension": dim, "Value": value, "Time": t, "Signal": val, "Label": label_idx})
        df = pd.DataFrame(all_data)
        g = sns.FacetGrid(df, row='Label', col='Dimension', sharex=True, sharey=False, height=1.8, aspect=3.0, margin_titles=True)
        g.map_dataframe(sns.lineplot, x='Time', y='Signal', hue='Value', palette='viridis', linewidth=1.0, alpha=0.7)
        g.add_legend(title='Latent Value', bbox_to_anchor=(1.02, 0.5), loc='center left')
        for ax, (label, dim) in zip(g.axes.flatten(), [(l, d) for l in range(num_classes) for d in latents]):
            factor_name = factors[latents.index(dim)]
            ax.set_title(f"L{label} | z[{dim}] — {factor_name}", fontsize=9)
        plt.subplots_adjust(right=0.88, hspace=0.25)
        plt.savefig(os.path.join(self.save_dir, "z_ablation.png"), dpi=300)
        plt.close()
        print(f"Latent single-dimension control plots saved to: {self.save_dir}")

    @torch.no_grad()
    def viz_mean_waveforms(self, mode="posterior", n_real=200, n_fake=200, label_mapping={"Norm": 0, "STTC": 1, "MI": 2, "HYP": 3}):
        """Plot mean waveforms for each label comparing real vs fake.

        Randomly sample up to `n_real`/`n_fake` per class to avoid class imbalance bias.
        """
        inv_label_map = {v: k for k, v in label_mapping.items()}
        self.tcvae.eval()
        real_pack = self.get_real_cached()
        fake_pack = self.get_fake_cached(mode, self.num_perclass)

        n_cols = 2
        n_rows = math.ceil(self.label_class / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 2.5))
        axes = axes.flatten()

        for label_idx in range(self.label_class):
            ax = axes[label_idx]
            if label_idx not in real_pack["by_class"]:
                ax.set_title(f"Label {label_idx} (no real)")
                ax.axis("off")
                continue
            Xr = real_pack["by_class"][label_idx]
            Xf = fake_pack["by_class"][label_idx]

            n_r = min(n_real, len(Xr))
            n_f = min(n_fake, len(Xf))
            idx_r = np.random.choice(len(Xr), n_r, replace=False)
            idx_f = np.random.choice(len(Xf), n_f, replace=False)
            real_sub = Xr[idx_r]
            fake_sub = Xf[idx_f]

            real_mean = real_sub.mean(axis=0)
            fake_mean = fake_sub.mean(axis=0)

            name = inv_label_map.get(label_idx, label_idx)
            ax.plot(real_mean, label="Real", linewidth=2, color='blue')
            ax.plot(fake_mean, label="Fake", linewidth=2, color='red')
            ax.set_title(f"Label {name}", fontsize=18, fontname="Times New Roman")
            ax.tick_params(axis="both", labelsize=14)
            ax.grid(False)
            if label_idx == 3:
                ax.legend(fontsize=16, loc='upper right')

        for i in range(self.label_class, len(axes)):
            axes[i].axis("off")

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f"mean_waveforms_{mode}.png")
        plt.savefig(save_path)
        plt.show()
        plt.close()

        print(f"All mean waveform subplots saved to: {save_path}")

    def viz_selected_latent_distribution(self, selected_latents, use_violin=True, n_cols=2):
        """Visualize class-wise distribution of selected latent dimensions (real samples only)."""
        label_names = ["NORM", "STTC", "MI", "HYP", "CD"]
        self.tcvae.eval()

        Zr = np.asarray(self.real_stats["z"]) 
        y_real = np.asarray(self.real_stats["labels"]) 

        if Zr.ndim == 3:
            Zr = Zr.squeeze(1)

        assert y_real.ndim == 2
        y_idx = np.argmax(y_real, axis=1)

        N, D = Zr.shape
        for d in selected_latents:
            assert d < D, f"latent {d} out of range (D={D})"

        K = self.label_class
        cmap = plt.get_cmap("tab10")

        n_latents = len(selected_latents)
        n_rows = int(np.ceil(n_latents / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), squeeze=False)
        axes = axes.flatten()

        for ax, latent_idx in zip(axes, selected_latents):
            data_by_class = []
            labels = []
            for label_idx in range(K):
                mask = (y_idx == label_idx)
                if mask.sum() == 0:
                    continue
                data_by_class.append(Zr[mask, latent_idx])
                labels.append(label_names[label_idx])

            if use_violin:
                parts = ax.violinplot(data_by_class, showmeans=True, showextrema=False)
                for i, body in enumerate(parts["bodies"]):
                    body.set_facecolor(cmap(i % 10))
                    body.set_edgecolor("black")
                    body.set_alpha(0.6)
                ax.set_xticks(range(1, len(labels) + 1))
                ax.set_xticklabels(labels, fontsize=12)
            else:
                for i, vals in enumerate(data_by_class):
                    sns.kdeplot(vals, ax=ax, color=cmap(i % 10), linewidth=2, label=labels[i])
                ax.legend(fontsize=7, frameon=False)

            ax.set_title(f"Latent dim{latent_idx}", fontsize=14)
            ax.grid(alpha=0.3)

        for ax in axes[len(selected_latents):]:
            ax.axis("off")

        latent_str = "_".join([f"z{d}" for d in selected_latents])
        save_path = os.path.join(self.save_dir, f"latent_distribution_{latent_str}.png")
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Selected latent distributions saved to: {save_path}")

    def probe_z_class_separability(self):
        """Linear probe to check if z contains class information."""
        z_mu = self.real_stats["mu"]
        real_labels = self.real_stats["labels"]
        if real_labels.ndim > 1:
            y = real_labels.argmax(axis=1)
        else:
            y = real_labels.numpy()

        X_train, X_val, y_train, y_val = train_test_split(z_mu, y, test_size=0.3, stratify=y, random_state=42)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        report = classification_report(y_val, y_pred, digits=4)
        print("=== Latent z -> y linear probe ===")
        print(f"Accuracy: {acc:.4f}")
        print(report)
        with open(os.path.join(self.save_dir, "z_linear_probe.txt"), "w") as f:
            f.write(f"Accuracy: {acc:.4f}\n\n")
            f.write(report)
        return acc

    def compute_and_save_class_conditional_prior(self, eps=1e-6, force_recompute=False):
        """Compute class-conditional ex-post Gaussian prior from training z_mu and labels, then save."""
        npz_path = os.path.join(self.save_dir, "class_conditional_prior.npz")
        meta_path = os.path.join(self.save_dir, "class_conditional_prior_meta.json")
        if os.path.exists(npz_path) and not force_recompute:
            print(f"Class-conditional prior already exists: {npz_path}")
            return npz_path

        z_mu = self.real_stats["mu"]
        if hasattr(z_mu, "detach"):
            z_mu = z_mu.detach().cpu().numpy()
        else:
            z_mu = np.asarray(z_mu)
        real_labels = self.real_stats["labels"]
        if real_labels.ndim > 1:
            y = real_labels.argmax(axis=1)
        else:
            y = real_labels.numpy() if hasattr(real_labels, "numpy") else np.asarray(real_labels)
        assert z_mu.ndim == 2, "z_mu must be [N, D]"
        assert len(z_mu) == len(y), "z_mu and y must have same length"
        N, D = z_mu.shape
        classes = np.unique(y)
        print(f"Computing class-conditional prior from {N} samples, latent_dim={D}")
        print(f"Classes: {classes.tolist()}")

        mu_dict = {}
        var_dict = {}
        count_dict = {}
        for c in classes:
            idx = np.where(y == c)[0]
            z_c = z_mu[idx]
            mu_c = z_c.mean(axis=0)
            var_c = z_c.var(axis=0) + eps
            mu_dict[int(c)] = mu_c.astype(np.float32)
            var_dict[int(c)] = var_c.astype(np.float32)
            count_dict[int(c)] = int(len(idx))
            print(f"  class {c}: N={len(idx)}")

        np.savez(npz_path, mu=mu_dict, var=var_dict, count=count_dict, classes=classes.astype(int))
        meta = {"type": "class-conditional ex-post Gaussian", "latent_dim": int(D), "num_samples": int(N), "num_classes": int(len(classes)), "eps": eps, "created_time": time.strftime("%Y-%m-%d %H:%M:%S"), "class_counts": count_dict}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved class-conditional prior to: {npz_path}")
        print(f"Saved meta to: {meta_path}")
        return npz_path

    def compute_and_save_real_signal_stats(self):
        """Compute and save class-conditional real_energy and real_var from training signals."""
        save_path = os.path.join(self.save_dir, "real_signal_stats.json")
        signals = self.real_stats["signals"]
        if isinstance(signals, torch.Tensor):
            signals = signals.detach().cpu().numpy()
        if signals.ndim == 3:
            signals = signals.squeeze(-1)
        assert signals.ndim == 2, "signals must be [N, T]"
        labels = self.real_stats["labels"]
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()
        if labels.ndim > 1:
            y = labels.argmax(axis=1)
        else:
            y = labels
        classes = np.unique(y)
        real_energy = {}
        real_var = {}
        class_counts = {}
        for c in classes:
            idx = np.where(y == c)[0]
            x_c = signals[idx]
            energy = np.linalg.norm(x_c, axis=1).mean()
            mean_x = x_c.mean(axis=0, keepdims=True)
            var = np.mean((x_c - mean_x) ** 2)
            real_energy[int(c)] = float(energy)
            real_var[int(c)] = float(var)
            class_counts[int(c)] = int(len(idx))
            print(f"  class {c}: N={len(idx)}, energy={energy:.4f}, var={var:.6f}")
        stats = {"real_energy": real_energy, "real_var": real_var, "class_counts": class_counts, "num_classes": len(classes), "created_time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"Saved real signal stats to: {save_path}")
        return stats

    def viz_fixed_z_vary_y(self, save_dir, z_dim_idx=None, z_value=0.0, use_zero_z=True):
        """Fix z and vary y to observe decoder conditioning effects."""
        self.tcvae.eval()
        num_classes = self.label_class
        latent_dim = self.tcvae.decoder.latent_dim
        if use_zero_z:
            z = torch.zeros(1, latent_dim, dtype=torch.float32)
        else:
            raise ValueError("use_zero_z=False not supported in this version")
        if z_dim_idx is not None:
            z[:] = 0.0
            z[0, z_dim_idx] = z_value
        z = z.to(next(self.tcvae.parameters()).device)
        all_data = []
        for label_idx in range(num_classes):
            label = torch.zeros(num_classes, dtype=torch.float32)
            label[label_idx] = 1.0
            label = label.unsqueeze(0).to(z.device)
            with torch.no_grad():
                decoded = self.tcvae.decode(z, label)
            decoded = decoded.cpu().numpy().reshape(-1)
            decoded = signal_smooth(decoded)
            for t, sig in enumerate(decoded):
                all_data.append({"Label": label_idx, "Time": t, "Signal": sig})
        df = pd.DataFrame(all_data)
        plt.figure(figsize=(8, 4))
        sns.lineplot(data=df, x="Time", y="Signal", hue="Label", palette="tab10", linewidth=2.0)
        plt.title("Fixed z, Vary y (label)")
        plt.xlabel("Time")
        plt.ylabel("Signal")
        plt.legend(title="Label")
        plt.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, "fixed_z_vary_y.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Fixed-z vary-y figure saved to: {out_path}")