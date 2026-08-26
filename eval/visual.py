import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import re
import torch
from sklearn.neighbors import NearestNeighbors
from matplotlib.ticker import FormatStrFormatter
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

import seaborn as sns
sns.set_theme(
    style="whitegrid",
    font="Times New Roman",
    rc={
        "font.family": "serif",
        "font.serif": ["Times New Roman"]
    }
)


class Visualizer:
    def __init__(self,
                 feature_names=None,embedding=None,labels=None,
                 save_dir="./",
                 dpi=300, palette="viridis", style="whitegrid", verbose=True):
        """General plotting helper for VAE latent space and feature visualization.
        """
        self.label_num = labels.shape[1]
        self.feature_names = feature_names
        self.embedding = embedding    

        self.save_dir = save_dir
        self.dpi = dpi
        self.palette = palette
        self.style = style
        self.verbose = verbose

        os.makedirs(save_dir, exist_ok=True)
        sns.set(style=self.style)

    def plot_scatter(self,features: np.ndarray,y_mask: np.ndarray = None,
                     top_pairs=None,
                     factors=None,latents=None,
                     max_points: int = 5000,  
                     ):
        """Plot scatter in latent space for two factors.
        """
        # --- input validation ---
        if top_pairs is not None:
            # mode 1: parse factors and latents from top_pairs
            if len(top_pairs) != 2:
                raise ValueError("top_pairs must contain two (factor, latent, R2) entries")
            factors = [p[0] for p in top_pairs]
            latents = [int(re.search(r'\d+', p[1]).group()) for p in top_pairs]
        elif factors is not None and latents is not None:
            
            if not (len(factors) == len(latents) == 2):
                raise ValueError("factors and latents must each have length 2")
        else:
            raise ValueError("Provide either top_pairs or (factors, latents)")

        # --- extract factor values ---
        # factor -> feature index
        idx1 = self.feature_names.index(factors[0])
        idx2 = self.feature_names.index(factors[1])
        vars1 = features[:, idx1]
        vars2 = features[:, idx2]
        col1, col2 = latents

        # --- ensure numpy arrays ---
        emb = self.embedding
        if hasattr(emb, "detach"):
            emb = emb.detach().cpu().numpy()
        if y_mask is not None:
            m = y_mask
            if hasattr(m, "detach"):
                m = m.detach().cpu().numpy()
            m = m.astype(bool)
            if m.ndim != 2 or m.shape[0] != emb.shape[0]:
                raise ValueError(
                    f"y_mask shape must be [N, F] with matching N to embedding. Got: {m.shape}, embedding N={emb.shape[0]}")
            valid = m[:, idx1] & m[:, idx2]
        else:
            valid = np.ones(emb.shape[0], dtype=bool)
        emb = emb[valid]
        vars1 = vars1[valid]
        vars2 = vars2[valid]
        
        N = emb.shape[0]
        if max_points is not None and max_points > 0 and N > max_points:
            rng = np.random.default_rng(42)
            keep_idx = rng.choice(N, size=max_points, replace=False)
            emb = emb[keep_idx]
            vars1 = vars1[keep_idx]
            vars2 = vars2[keep_idx]

        # --- build DataFrame ---
        df = pd.DataFrame({
            "x": emb[:, col1],"y":emb[:, col2],
            factors[0]: vars1,  factors[1]: vars2})
        df_long = df.melt(id_vars=["x", "y"], var_name="Feature", value_name="Value")

        # --- plot ---
        sns.set(style="whitegrid")
        g = sns.FacetGrid(df_long, col="Feature", height=4, aspect=1)
        g.set_titles(col_template="Focus Feature: {col_name}")
        g.map_dataframe(sns.scatterplot, x="x", y="y", hue="Value", s=10, alpha=0.8, palette=self.palette)
        g.set_axis_labels(f"Latent dim {col1}", f"Latent dim {col2}")
        g.add_legend(title="feature-value")

        out_path = os.path.join(self.save_dir, "embedding_scatter.png")
        g.fig.savefig(out_path, dpi=self.dpi, bbox_inches="tight")
        plt.show()

        print(f"Scatter plot saved: {out_path}")


    def plot_latent_facetgrid(self,model,latent_range=np.linspace(-10, 10, 10),
                              top_pairs=None,
                              factors=None,latents=None,annotation_dict=None):
        """Plot reconstructed signals while varying latent dimensions.
        """
        # --- input handling ---
        if top_pairs is not None:
            if len(top_pairs) != 2:
                raise ValueError("top_pairs must contain exactly two (factor, latent, R2) tuples")

            factors = [p[0] for p in top_pairs]
            latents = [int(re.search(r'\d+', p[1]).group()) for p in top_pairs]
        elif factors is not None and latents is not None:
            if not len(factors) == len(latents):
                raise ValueError("factors and latents must have equal length")
        else:
            raise ValueError("Provide either top_pairs or (factors, latents)")

        # --- build data ---
        latent_means = np.mean(self.embedding, axis=0)
        all_data = []

        # placeholder label for conditional models
        label = torch.zeros(self.label_num, dtype=torch.float32)
        for dim in latents:
            for value in latent_range:
                
                z = np.zeros(self.embedding.shape[1])
                z[dim] = value
                z = torch.tensor(z, dtype=torch.float32).unsqueeze(0)   #[1,12]
   
                decoded = model.decode(z, label.unsqueeze(0)) #[1,250]
                decoded = signal_smooth(decoded.cpu().detach().numpy().reshape(-1))
                for t, val in enumerate(decoded):
                    all_data.append({
                        'Dimension': dim,
                        'Value': int(value),
                        'Index': t,
                        'Signal': val
                    })
        df = pd.DataFrame(all_data)

        # --- FacetGrid plotting ---
        df['Value'] = df['Value'].astype(float)
        unique_vals = sorted(df['Value'].unique())
        g = sns.FacetGrid(df,
            col='Dimension',col_wrap=1,col_order=latents,
            sharex=True, sharey=False,
            height=1.5, aspect=3.5,
            hue='Value',hue_order=unique_vals,palette="plasma")
        g.map(sns.lineplot, 'Index', 'Signal', linewidth=1.5)

        g.add_legend(
            title='Latent Value',
            bbox_to_anchor=(1, 0.5),
            loc='center left'
        )
        legend = g._legend
        legend.set_title("Latent Value", prop={"family": "Times New Roman", "size": 11})
        for text in legend.get_texts():
            text.set_fontname("Times New Roman")
            text.set_fontsize(10)

        plt.subplots_adjust(right=0.8)
        for ax, dim, name in zip(g.axes.flatten(), latents, factors):
            ax.set_title(f"Dimension {dim} — {name}", fontname="Times New Roman", fontsize=12)
            if annotation_dict is not None and dim in annotation_dict:
                label_text = annotation_dict[dim]
                ax.text(
                    0.98, 0.85,  # top-right corner
                    label_text,
                    transform=ax.transAxes,
                    fontsize=10,
                    fontname="Times New Roman",
                    color="dimgray",
                    ha="right",
                    va="top",
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor="white",
                        edgecolor="black",
                        linewidth=0.8,
                        alpha=0.85
                    )
                )
            ax.set_xlim(left=0)
            ax.tick_params(axis='both', labelsize=10)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontname("Times New Roman")
        # --- save figure ---
        plt.tight_layout(pad=0.5)
        plt.draw()
        
        for ax in g.axes.flatten():
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontname("Times New Roman")
                label.set_fontsize(10)
            
            ax.set_ylabel(
                "Signal",
                fontname="Times New Roman",
                fontsize=11
            )
        
        for ax in g.fig.axes:
            if ax.get_xlabel():
                ax.set_xlabel(
                    ax.get_xlabel(),
                    fontname="Times New Roman",
                    fontsize=12
                )

        path_save = os.path.join(self.save_dir, "latent_facetgrid.png")
        plt.savefig(path_save, dpi=float(self.dpi), bbox_inches="tight")
        plt.show()
        print(f"Latent facetgrid saved to: {path_save}")