import os
import json
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from eval.tools import Tools

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['axes.unicode_minus'] = False

def extract_top_from_readable(readable_df, top_k=2):
    """Extract top_k distinct factors from a readable R2 table.

    Prefer entries in Feature_0 then fall back to Feature_1, Feature_2, ...
    For each factor select the latent with the highest R².
    Returns list of tuples (factor, latent, R2).
    """
    feat_cols = sorted(
        [c for c in readable_df.columns if c.startswith("Feature_")],
        key=lambda c: int(c.split("_")[1])
    )
    best_for_factor = {}

    for feat_col in feat_cols:
        for _, row in readable_df.iterrows():
            latent  = row["Dimension"]
            feat_str = row.get(feat_col, "")
            if not isinstance(feat_str, str) or ":" not in feat_str:
                continue
            name_part, val_part = feat_str.split(":", 1)
            factor = name_part.strip()
            try:
                r2 = float(val_part.strip())
            except ValueError:
                continue
            if factor not in best_for_factor or r2 > best_for_factor[factor][1]:
                best_for_factor[factor] = (latent, r2)

        if len(best_for_factor) >= top_k:
            break

    triples = [
        (factor, latent, r2)
        for factor, (latent, r2) in best_for_factor.items()
    ]
    triples.sort(key=lambda x: x[2], reverse=True)
    return triples[:top_k]

class R2Analyzer:
    def __init__(self, feature_names=None, min_samples=5000, save_dir="../results"):
        """R² analysis helper for latent vs factor relationships.

        Args:
            feature_names: list of ground-truth factor names.
            min_samples: minimum valid samples when using masked mode.
            save_dir: directory to save results.
        """
        self.feature_names = feature_names
        self.min_samples = min_samples
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.df_R2 = None

    def compute_R2(self, z, y, y_mask=None):
        """Compute R² between each latent dimension and each factor.
        """
        n_latent = z.shape[1]
        n_features = y.shape[1]
        R2_matrix = np.zeros((n_latent, n_features))

        for i in range(n_latent):
            zi = z[:, i].reshape(-1, 1)
            for j in range(n_features):
                z_j, y_j, is_valid = Tools.select_valid_features(z=zi, y=y, j=j,
                                                                 y_mask=y_mask, min_samples=self.min_samples)
                if not is_valid:
                    print(f"Feature {j} is invalid, skipping.")
                    R2_matrix[i, j] = np.nan
                    continue

                model = LinearRegression(fit_intercept=True).fit(z_j, y_j)
                y_pred = model.predict(z_j)
                R2_matrix[i, j] = r2_score(y_j, y_pred)

        self.df_R2 = pd.DataFrame(
            R2_matrix,
            index=[f"z{i}" for i in range(n_latent)],
            columns=self.feature_names
        )
        return self.df_R2

    def readable_SAP_save(self, top_k=3, filename="r2_analysis.xlsx"):
        """Produce human-readable R² report and compute SAP score.
        """
        assert self.df_R2 is not None, "Please run compute_R2 first."
        df = self.df_R2
        
        rows = []
        for latent in df.index:
            s = df.loc[latent].sort_values(ascending=False)
            top_items = s.head(top_k)

            row = {"Dimension": latent}
            for i, (feat, r2) in enumerate(top_items.items()):
                row[f"Feature_{i}"] = f"{feat}: {r2:.5f}"
            rows.append(row)

        
        max_cols = max(len(r) - 1 for r in rows)
        columns = ["Dimension"] + [f"Feature_{i}" for i in range(max_cols)]
        for row in rows:
            for c in columns:
                row.setdefault(c, "")
        readable_df = pd.DataFrame(rows, columns=columns)

        
        def extract_value(s):
            try:
                return float(s.split(":")[1])
            except:
                return -1
        readable_df = readable_df.sort_values(
            by="Feature_0",
            key=lambda col: col.apply(extract_value),
            ascending=False
        ).reset_index(drop=True)

        SAP_list = []
        for feat in df.columns:
            col = df[feat].dropna().values
            if len(col) < 2:
                SAP = np.nan
            else:
                top2, top1 = np.sort(col)[-2:]
                SAP = top1 - top2
            SAP_list.append(SAP)
        sap_score = float(np.nanmean(SAP_list))
        df_with_SAP = df.copy()
        df_with_SAP.loc["SAP"] = SAP_list

        if self.save_dir is not None:
            save_path = os.path.join(self.save_dir, filename)
            with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
                df_with_SAP.to_excel(writer, sheet_name="R2_raw+SAP")
                readable_df.to_excel(writer, sheet_name="R2_readable", index=False)
            print(f"R² results saved to: {save_path}")

        
        top_pairs = extract_top_from_readable(readable_df)
        return top_pairs,sap_score

    def plot_heatmap(self, prefix="R2", figsize=(8, 6), cmap="coolwarm"):
        """Plot R² heatmap with features sorted by importance.

        Latent dimensions keep their original order on the x-axis; features are sorted by max R².
        """
        assert self.df_R2 is not None, "Please run compute_R2 first"
        df = self.df_R2.copy()
        feature_order = df.max(axis=0).sort_values(ascending=False).index
        df = df[feature_order]
        plt.figure(figsize=figsize)
        sns.heatmap(df.T, annot=False, cmap=cmap, cbar=True)

        plt.title("R² Heatmap (Features Sorted, Latents in Original Order)")
        plt.xlabel("Dimension (latent order unchanged)")
        plt.ylabel("Feature (sorted by importance)")

        fig_path = os.path.join(self.save_dir, f"{prefix}_heatmap_sorted_feature.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"R² heatmap saved to {fig_path}")

    def compute_DCI(self):
        """Compute DCI metrics (Disentanglement, Completeness, Informativeness) from R² matrix."""
        assert self.df_R2 is not None, "Please run compute_R2 first"

        I = self.df_R2.values.copy().astype(float)
        I = np.nan_to_num(I, nan=0.0)
        I[I < 0] = 0.0

        n_latent, n_feat = I.shape
        eps = 1e-12

        
        row_sum = I.sum(axis=1, keepdims=True)
        valid_row = (row_sum.squeeze() > 0)
        P = np.zeros_like(I)
        P[valid_row] = I[valid_row] / row_sum[valid_row]
        H_row = np.zeros(n_latent)
        H_row[valid_row] = -(P[valid_row] * np.log(P[valid_row] + eps)).sum(axis=1)
        H_row_norm = H_row / (np.log(n_feat) + eps)
        disent_per_dim = 1.0 - H_row_norm
        latent_importance = row_sum.squeeze()
        total_imp = latent_importance.sum() + eps
        rho = latent_importance / total_imp
        disent_score = float((rho * disent_per_dim).sum())

        col_sum = I.sum(axis=0, keepdims=True)
        valid_col = (col_sum.squeeze() > 0)
        Q = np.zeros_like(I)
        Q[:, valid_col] = I[:, valid_col] / col_sum[:, valid_col]
        H_col = np.zeros(n_feat)
        H_col[valid_col] = -(Q[:, valid_col] * np.log(Q[:, valid_col] + eps)).sum(axis=0)
        H_col_norm = H_col / (np.log(n_latent) + eps)
        comp_per_feat = 1.0 - H_col_norm
        feat_importance = col_sum.squeeze()
        total_feat_imp = feat_importance.sum() + eps
        theta = feat_importance / total_feat_imp
        comp_score = float((theta * comp_per_feat).sum())

        info_easy_per_feat = I.max(axis=0)
        info_easy_score = float(info_easy_per_feat.mean())

        self.disent_per_dim = disent_per_dim
        self.comp_per_feat = comp_per_feat
        self.info_easy_per_feat = info_easy_per_feat

        return disent_score, comp_score, info_easy_score

    def compute_DCI_info_full(self, z, y, y_mask=None, test_ratio=0.2, random_state=0):
        """Compute full DCI informativeness by training regressors z -> y per factor."""
        n_feat = len(self.feature_names)
        info_per_feat = np.zeros(n_feat)

        for j in range(n_feat):
            yj = y[:, j]
            if y_mask is not None:
                mask_j = y_mask[:, j]
                z_j = z[mask_j]
                yj = yj[mask_j]
            else:
                z_j = z
            if len(yj) < 20:
                info_per_feat[j] = 0.0
                continue
            if np.allclose(yj, yj[0]):
                info_per_feat[j] = 0.0
                continue

            Z_train, Z_test, y_train, y_test = train_test_split(
                z_j, yj, test_size=test_ratio, random_state=random_state
            )

            regr = GradientBoostingRegressor(random_state=random_state)
            regr.fit(Z_train, y_train)

            y_pred = regr.predict(Z_test)
            r2 = r2_score(y_test, y_pred)
            info_per_feat[j] = max(r2, 0.0)

        info_full_score = float(info_per_feat.mean())
        self.info_full_per_feat = info_per_feat
        return info_full_score