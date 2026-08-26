import os
import numpy as np
import pandas as pd
import re
import torch

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['axes.unicode_minus'] = False

class JacobianAnalyzer:
    """Compute decoder Jacobians from latent traversals and visualize results."""
    def __init__(self, model, embedding, save_dir, label_num=0):
        self.model = model
        self.embedding = embedding
        self.save_dir = save_dir
        self.label_num = label_num

        
        self.z_mean = np.mean(self.embedding, axis=0).astype(np.float32)

        self.jacobians = None

    def _compute_jacobian_at_mean(self, dim, delta=1e-2):
        """Compute a single Jacobian column at the latent mean via finite differences."""
        z0 = torch.tensor(self.z_mean, dtype=torch.float32)

        z_plus = z0.clone()
        z_minus = z0.clone()
        z_plus[dim] += delta
        z_minus[dim] -= delta

        label = torch.zeros(self.label_num, dtype=torch.float32)
        dec_plus = self.model.decode(z_plus.unsqueeze(0), label.unsqueeze(0))[0].detach().cpu().numpy()
        dec_minus = self.model.decode(z_minus.unsqueeze(0), label.unsqueeze(0))[0].detach().cpu().numpy()

        J_col = (dec_plus - dec_minus) / (2 * delta)
        return J_col.reshape(-1)

    def compute_J(self, jacobian_delta=1e-2, top_pairs=None,
                  latents=None):
        """Compute Jacobian columns for specified latents.

        Input can be a list of latent indices or `top_pairs` as returned by R2 analysis.
        Returns a dict mapping dim -> Jacobian column (1D array).
        """
        
        if top_pairs is not None:
            if len(top_pairs) != 2:
                raise ValueError("top_pairs must contain exactly two (factor, latent, R2) tuples")

            latents = [int(re.search(r'\d+', p[1]).group()) for p in top_pairs]

        
        jacobians = {}
        for dim in latents:
            J_col = self._compute_jacobian_at_mean(dim, delta=jacobian_delta)
            jacobians[dim] = J_col
        self.jacobians = jacobians
        return self.jacobians

    def compute_orthogonality(self):
        """Compute pairwise cosine similarities and an overall orthogonality score."""
        assert self.jacobians is not None, "Call compute_J first."
        keys = list(self.jacobians.keys())
        n = len(keys)
        cos_values = []
        for i in range(n):
            for j in range(i + 1, n):
                v1 = self.jacobians[keys[i]]
                v2 = self.jacobians[keys[j]]
                cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
                cos_values.append(abs(cos))
        orth_score = np.mean(cos_values) if len(cos_values) > 0 else 0.0
        return orth_score, cos_values

    def compute_locality(self):
        """Compute a locality score for each latent based on Jacobian distribution."""
        assert self.jacobians is not None, "Call compute_J first."
        locality_scores = {}
        for dim, J in self.jacobians.items():
            v = np.abs(J)
            p = v / (v.sum() + 1e-12)

            entropy = -np.sum(p * np.log(p + 1e-12))
            entropy_max = np.log(len(p))

            locality = 1.0 - entropy / (entropy_max + 1e-12)
            locality_scores[dim] = locality
        locality_str = ", ".join([f"z{dim}: {loc:.4f}" for dim, loc in locality_scores.items()])
        return locality_str

    def plot_jacobian_heatmap(self, ecg_signal=None, title_dict=None, cmap="viridis",
                              r_peak=100, s_peak=108, t_peak=170, fs=250):
        """Plot Jacobian heatmaps, optionally with a reference ECG signal on top."""
        latent_dims = list(self.jacobians.keys())
        n_latents = len(latent_dims)
        total_rows = n_latents + (1 if ecg_signal is not None else 0)

        fig, axes = plt.subplots(total_rows, 1, figsize=(6, 0.9 * total_rows), sharex=True)

        if total_rows == 1:
            axes = [axes]
        row_id = 0

        T = None

        if ecg_signal is not None:
            ax = axes[row_id]
            ax.plot(ecg_signal, linewidth=2, color='steelblue')
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
            ax.set_ylabel("signal", fontname="Times New Roman", fontsize=10, rotation=90)
            for label in ax.get_yticklabels():
                label.set_fontname("Times New Roman")
                label.set_fontsize(10)

            ax.axvspan(r_peak - 4, r_peak + 6, color='red', alpha=0.25, label="R")
            ax.axvspan(s_peak - 2, s_peak + 6, color='orange', alpha=0.25, label="S")
            ax.axvspan(t_peak - 7, t_peak + 15, color='blue', alpha=0.25, label="T")

            y_text = -0.01
            ax.text(r_peak / len(ecg_signal), y_text, 'R',
                transform=ax.transAxes, ha='center', va='top', fontname="Times New Roman",
                fontsize=10, color='red', fontweight='bold')
            ax.text(s_peak / len(ecg_signal), y_text, 'S',
                transform=ax.transAxes, ha='center', va='top', fontname="Times New Roman",
                fontsize=10, color='orange', fontweight='bold')
            ax.text(t_peak / len(ecg_signal), y_text, 'T',
                transform=ax.transAxes, ha='center', va='top', fontname="Times New Roman",
                fontsize=10, color='blue', fontweight='bold')
            ax.set_title("Reference ECG", loc="left", fontsize=12, fontname="Times New Roman")
            row_id += 1

            pos = ax.get_position()
            ax.set_position([pos.x0, pos.y0, pos.width * 0.8, pos.height])

        
        for dim in latent_dims:
            ax = axes[row_id]
            J = np.abs(self.jacobians[dim]).reshape(1, -1)

            if T is None:
                T = J.shape[1]

            hm = sns.heatmap(J, ax=ax, cmap=cmap, cbar=True,
                             yticklabels=False, xticklabels=False)
            cbar = hm.collections[0].colorbar
            for label in cbar.ax.get_yticklabels():
                label.set_fontname("Times New Roman")
                label.set_fontsize(9)
            step = max(1, T // 5)
            ax.set_xlim(0, T)
            ax.set_xticks(range(0, T + 1, step))
            ax.set_xticklabels(range(0, T + 1, step), fontname="Times New Roman", fontsize=10)
            label = title_dict.get(dim, f"Jacobian z{dim}") if title_dict else f"Jacobian z{dim}"
            ax.text(0.01, 0.75, label, transform=ax.transAxes, color="white", fontname="Times New Roman",
                    fontsize=12)

            row_id += 1

        fig.text(
            0.5, -0.02,
            "Index",
            ha="center", va="bottom",
            fontname="Times New Roman",
            fontsize=10)

        save_path = os.path.join(self.save_dir, "jacobian_final_visual.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()