import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


class Tools:

    """Utilities for selecting valid samples/features and saving DCI results."""
    @staticmethod
    def select_valid_samples(z, y, y_mask=None, mode="masked"):
        if mode == "masked":
            if y_mask is None:
                raise ValueError("y_mask is required when mode='masked'")
            mask = y_mask.all(axis=1)
            return z[mask], y[mask], y_mask[mask]
        else:
            return z, y, y_mask

    @staticmethod
    def select_valid_features(z, y, j, y_mask=None, min_samples=10000):
        """Select valid samples for feature `j` using optional `y_mask`.

        Returns (z_j, y_j, is_valid). If fewer than `min_samples` valid samples,
        returns (None, None, False).
        """
        if y_mask is not None:
            mask_j = y_mask[:, j].astype(bool)
            if np.sum(mask_j) < min_samples:
                return None, None, False
            z_j = z[mask_j, :]
            y_j = y[mask_j, j]
        else:
            # no mask provided: keep all samples
            z_j = z
            y_j = y[:, j]
        # ensure no NaN in selected feature
        assert not np.isnan(y_j).any(), f"feature {j} contains NaN"
        return z_j, y_j, True

    @staticmethod
    def save_DCI_scores(disent, comp, info_easy_per_feat,feature_names, save_dir,
                        info_full_per_feat=None):
        """Save DCI results to an Excel file with multiple sheets.

        Writes disentanglement per-dim, completeness per-feature, and info per-feature.
        """
        save_path = os.path.join(save_dir, "DCI_scores.xlsx")
        df_disent = pd.DataFrame({
            "latent_dim": [f"z{i}" for i in range(len(disent))],
            "disentanglement": disent
        })
        df_comp = pd.DataFrame({
            "feature": feature_names,
            "completeness": comp
        })
        df_info= pd.DataFrame({
            "feature": feature_names,
            "info_easy": info_easy_per_feat
        })
        # include full info column when provided
        if info_full_per_feat is not None:
            df_info["info_full"] = info_full_per_feat
        with pd.ExcelWriter(save_path) as writer:
            df_disent.to_excel(writer, sheet_name="disent_per_dim", index=False)
            df_comp.to_excel(writer, sheet_name="comp_per_feat", index=False)
            df_info.to_excel(writer, sheet_name="info_per_feat", index=False)
        print(f"Saved DCI scores to: {save_path}")