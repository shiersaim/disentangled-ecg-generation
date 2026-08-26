"""MIG (Mutual Information Gap) computation utilities."""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import mutual_info_score
from eval.tools import Tools
from typing import Optional, List, Dict

def entropy(labels):
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0.0
    uniq, counts = np.unique(labels, return_counts=True)
    probs = counts.astype(float) / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log(probs))

def _infer_y_mode(y: np.ndarray,
                  force_mode: Optional[str] = None,
                  discrete_max_unique_ratio: float = 0.02,
                  discrete_max_classes: int = 50) -> str:
    """Decide binning strategy for a factor y.

    Returns one of: "discrete", "continuous_uniform", or "continuous_quantile".
    """
    if force_mode is not None:
        return force_mode

    y_flat = y.ravel()
    uniq = np.unique(y_flat)
    uniq_ratio = uniq.size / max(1, y_flat.size)
    is_integerish = np.allclose(y_flat, np.round(y_flat), atol=1e-6)

    if is_integerish and uniq.size <= discrete_max_classes:
        return "discrete"
    if uniq_ratio <= discrete_max_unique_ratio and uniq.size <= max(discrete_max_classes, 5):
        return "discrete"

    q05, q50, q95 = np.quantile(y_flat, [0.05, 0.5, 0.95])
    y_range = float(np.max(y_flat) - np.min(y_flat))
    central = float(q95 - q05)
    if y_range > 1e-12 and central / y_range < 0.2:
        return "continuous_quantile"
    return "continuous_uniform"

def _encode_discrete(y: np.ndarray, max_classes: int = 200) -> np.ndarray:
    """Encode discrete labels to integers 0..C-1.

    If there are too many unique values a fallback ranking-based compression is applied.
    """
    uniq = np.unique(y)
    if uniq.size > max_classes:
        ranks = np.argsort(np.argsort(y))
        edges = np.quantile(ranks, np.linspace(0, 1, max_classes + 1))
        disc = np.digitize(ranks, edges[1:-1], right=False).astype(int)
        return disc
    _, inv = np.unique(y, return_inverse=True)
    return inv.astype(int)

def _bin_continuous(y: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    """Bin continuous y into ordinal bins 0..n_bins-1.

    `strategy` must be either "uniform" or "quantile".
    """
    y = y.reshape(-1, 1)
    disc = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy=strategy,
        subsample=None
    ).fit_transform(y).ravel().astype(int)
    return disc

class MIGAnalyzer:
    def __init__(self, feature_names=None, min_samples=10000):
        """MIG analyzer for computing Mutual Information Gap per factor.
        """
        self.feature_names = feature_names
        self.min_samples = min_samples
        self.results = {}

    def compute_mig(self, z, y, n_bins=20, y_mask=None,
                    feature_names: Optional[List[str]] = None,
                    y_mode_map: Optional[Dict[str, str]] = None,
                    discrete_max_classes: int = 50,
                    z_strategy: str = "quantile",
                    fit_z_per_factor: bool = False):
        """Compute MIG between latent variables `z` and ground-truth factors `y`.
        """
        N, D = z.shape
        K = y.shape[1]
        assert y.shape[0] == N, "z and y must have same N"

        migs = []
        for j in range(K):
            idx = np.arange(N) if y_mask is None else np.flatnonzero(y_mask[:, j])
            if idx.size < self.min_samples:
                migs.append(np.nan)
                continue
            z_sub = z[idx]
            y_sub = y[idx, j].astype(float)

            if fit_z_per_factor:
                z_disc = KBinsDiscretizer(
                    n_bins=n_bins,
                    encode="ordinal",
                    strategy=z_strategy,
                    subsample=None
                ).fit_transform(z_sub).astype(int)
            else:
                z_disc = KBinsDiscretizer(
                    n_bins=n_bins,
                    encode="ordinal",
                    strategy=z_strategy,
                    subsample=None
                ).fit_transform(z).astype(int)[idx]

            force_mode = None
            if y_mode_map is not None and feature_names is not None:
                name = feature_names[j]
                force_mode = y_mode_map.get(name, None)
            mode = _infer_y_mode(
                y_sub,
                force_mode=force_mode,
                discrete_max_classes=discrete_max_classes
            )
            if mode == "discrete":
                uniq = np.unique(y_sub)
                if uniq.size > discrete_max_classes:
                    y_disc = _bin_continuous(y_sub, n_bins=n_bins, strategy="quantile")
                else:
                    y_disc = _encode_discrete(y_sub, max_classes=discrete_max_classes)
            elif mode == "continuous_quantile":
                y_disc = _bin_continuous(y_sub, n_bins=n_bins, strategy="quantile")
            else:
                y_disc = _bin_continuous(y_sub, n_bins=n_bins, strategy="uniform")

            
            mi_j = []
            for i in range(D):
                mi_ij = mutual_info_score(z_disc[:,i], y_disc)
                mi_j.append(mi_ij)
            mi_j = np.array(mi_j)

            
            sorted_mi = np.sort(mi_j)[::-1]
            H_y = mutual_info_score(y_disc, y_disc)
            if H_y > 1e-12 and len(sorted_mi) > 1:
                mig = (sorted_mi[0] - sorted_mi[1]) / H_y
                migs.append(mig)
            else:
                migs.append(np.nan)

        
        valid_migs = [m for m in migs if not np.isnan(m)]
        MIG_score = np.mean(valid_migs) if len(valid_migs) > 0 else 0.0

        return migs, MIG_score

    def MIG_bins(self, z, y, bins_list, y_mask=None):
        """Sweep multiple n_bins values and record MIG results."""
        self.results = {}
        for n_bins in bins_list:
            migs, score = self.compute_mig(z, y, n_bins=n_bins, y_mask=y_mask)
            self.results[n_bins] = {"migs": migs, "score": score}
        return self.results

    def save_MIG_result(self, save_dir="../results", plot=True,selected_n_bins = 10
                        , factors: Optional[List[str]] = None):
        """Save MIG sweep results to CSV and optionally plot per-feature MIG curves."""
        if not self.results:
            raise ValueError("No results to save, run MIG_bins first")
        rows = []
        for n_bins, res in self.results.items():
            row = {"n_bins": n_bins}
            for idx, val in enumerate(res["migs"]):
                if self.feature_names is not None:
                    name = self.feature_names[idx]
                else:
                    name = f"factor_{idx}"
                row[name] = val
            row["MIG"] = res["score"]
            rows.append(row)

        df = pd.DataFrame(rows)

        if self.feature_names is not None:
            cols = ["n_bins"] + list(self.feature_names) + ["mig"]
            df = df.reindex(columns=cols)

        if factors is not None and self.feature_names is not None:
            missing = [f for f in factors if f not in self.feature_names]
            if missing:
                print(f"[WARN] Some factors are missing and will be ignored: {missing}")
            valid_factors = [f for f in factors if f in self.feature_names]
            def _mean_mig(row):
                vals = [row[f] for f in valid_factors if f in row.index and not pd.isna(row[f])]
                return np.mean(vals) if len(vals) > 0 else np.nan
            df["MIG_score"] = df.apply(_mean_mig, axis=1)

        filepath = "mig_results_syn.csv"
        df.to_csv(os.path.join(save_dir, filepath), index=False, float_format="%.6f")
        print(f"Results saved to {filepath}")

        
        img_path = None
        if plot and self.feature_names is not None:
            plt.figure(figsize=(max(8, len(self.feature_names) * 0.5), 5))
            for n_bins, res in self.results.items():
                mig_values = [val if val is not None else np.nan for val in res["migs"]]
                plt.plot(self.feature_names, mig_values, marker='o', label=f"n_bins={n_bins}")

            plt.xlabel("Features")
            plt.ylabel("MIG")
            plt.title("MIG per feature for different n_bins")
            plt.xticks(rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()

            img_path = "_MIG_plot_syn2.png"
            plt.savefig(os.path.join(save_dir, img_path), dpi=300)
            plt.close()
            print(f"Plot saved to {img_path}")
    
        if selected_n_bins not in df["n_bins"].values:
            raise ValueError(f"Selected n_bins={selected_n_bins} not found in MIG results.")
        selected_row = df.loc[df["n_bins"] == selected_n_bins].iloc[0]
        mig = selected_row["MIG"]
        MIG_score = (
            selected_row["MIG_score"] if "MIG_score" in df.columns else np.nan
        )
        return mig, MIG_score, selected_n_bins