"""PCA-based visualization utilities for ECG latent and signal spaces.
"""
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os

class PCASingleBeat:
    """PCA utilities for single-beat analysis.
    """

    def __init__(self, dataset,save_dir):
        self.dataset = dataset
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self._load_all_data()
        self.cache = {}

    def _load_all_data(self):
        signals = []
        labels = []
        loader = DataLoader(self.dataset, batch_size=512, shuffle=False)
        for x, y, _, _ in loader:
            signals.append(x.squeeze(-1))
            labels.append(y)

        self.signals = np.concatenate(signals, axis=0)
        self.labels = np.concatenate(labels, axis=0)
        self.label_classes = self.labels.shape[1]

    def sample_per_class(self, num_perclass,mode="pure", seed=42, force_resample=False):
        """
        Randomly sample equal number of beats per class and cache them.
        """
        cache_key = f"{mode}_{num_perclass}"

        if (cache_key in self.cache) and not force_resample:
            print(f"[PCAInspector] Using cached samples: {cache_key}")
            return self.cache[cache_key]

        rng = np.random.default_rng(seed)
        X_list, y_list = [], []
        for c in range(self.label_classes):
            y_all = self.labels
            if mode == "pure":
                idx = np.where((y_all[:, c] == 1) & (y_all.sum(axis=1) == 1))[0]
            else:
                raise ValueError(f"Unknown mode: {mode}")
            if len(idx) < num_perclass:
                print(f"[PCAInspector][WARN] class {c}: only {len(idx)} samples < {num_perclass}, skipped.")
                continue
            chosen = rng.choice(idx, size=num_perclass, replace=False)
            X_list.append(self.signals[chosen])
            y_list.append(np.full(num_perclass, c))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        self.cache[cache_key] = {"X": X, "y": y}
        return {"X": X, "y": y}

    def pca_realSignal_withLabel(self,num_perclass=200,n_components=2,
        figsize=(6, 5),alpha=0.4):
        """
        PCA-1A: PCA on raw waveform space
        """
        data = self.sample_per_class(num_perclass,mode="pure")
        X = data["X"]
        y = data["y"]

        
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)

        
        plt.figure(figsize=figsize)
        for c in range(self.label_classes):
            idx = y == c
            plt.scatter(
                X_pca[idx, 0],
                X_pca[idx, 1],
                s=10,
                alpha=alpha,
                label=f"class {c}"
            )

        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA-1A: Raw Waveform Space (One-hot Classes)")
        plt.legend(markerscale=2)

        plt.savefig(os.path.join(self.save_dir, "signal_PCA.png"), dpi=300, bbox_inches="tight")
        plt.show()

    def pca_realLatent_withLabel(self,model,device,
            num_perclass=200,mode="pure",n_components=2,):
        """
        PCA-1B: PCA on encoder latent space (z)
        """
        
        data = self.sample_per_class(num_perclass=num_perclass, mode=mode, seed=42)
        X = data["X"]
        y = data["y"]

        
        model.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X).float().to(device)
            X_tensor = X_tensor.unsqueeze(-1)
            mu, logvar, _ = model.get_latent(X_tensor)
            z = mu.cpu().numpy()

        
        pca = PCA(n_components=n_components)
        z_pca = pca.fit_transform(z)

        
        plt.figure(figsize=(6, 5))
        valid_classes = np.unique(y)

        for c in valid_classes:
            idx = (y == c)
            plt.scatter(
                z_pca[idx, 0],
                z_pca[idx, 1],
                s=10,
                alpha=0.4,
                label=f"class {c}"
            )
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA-1B: Encoder Latent Space (Pure One-hot)")
        plt.legend(markerscale=2)

        plt.savefig(os.path.join(self.save_dir, "latent_z.png"), dpi=300, bbox_inches="tight")
        plt.show()

        return z_pca, y

    def pca_latent_two_classes(self,model,device,classes=(0, 1),
            num_perclass=200,
            mode="pure",
            save_name="pca_1b_latent_two_classes.png"
    ):

        data = self.sample_per_class(num_perclass=num_perclass, mode=mode, seed=42)
        X, y = data["X"], data["y"]

        
        classes = tuple(classes)
        mask = np.isin(y, np.array(classes))
        X_sub = X[mask]
        y_sub = y[mask]
        if len(X_sub) == 0:
            raise RuntimeError(f"No samples found for classes={classes}. Check sampling mode/labels.")

        
        model.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_sub).float().to(device)
            X_tensor = X_tensor.unsqueeze(-1)
            mu, logvar, _ = model.get_latent(X_tensor)
            Z = mu.cpu().numpy()

        
        pca = PCA(n_components=2)
        Z_pca = pca.fit_transform(Z)

        
        plt.figure(figsize=(6, 5))
        for c in classes:
            idx = (y_sub == c)
            plt.scatter(Z_pca[idx, 0], Z_pca[idx, 1],
                        s=12, alpha=0.5, label=f"class {c}")

        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title(f"PCA-1B: Latent μ (classes {classes}, {mode})")
        plt.legend(markerscale=2)

        save_path = os.path.join(self.save_dir, save_name) if hasattr(self, "save_dir") else save_name
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

        return Z_pca, y_sub