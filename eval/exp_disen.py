import torch
from torch.utils.data import DataLoader
import numpy as np
import os
from eval.mig import MIGAnalyzer
from eval.R2 import R2Analyzer
from eval.visual import Visualizer
from eval.tools import Tools


def custom_collate_fn(batch):
    xs, ys, feats, feat_masks = zip(*batch)
    xs = torch.stack(xs)
    if ys[0].numel() > 0:
        ys = torch.stack(ys)
    else:
        ys = None
    if feats[0].numel() > 0:
        feats = torch.stack(feats)
    else:
        feats = None
    if feat_masks[0].numel() > 0:
        feat_masks = torch.stack(feat_masks)
    else:
        feat_masks = None
    return xs, ys, feats, feat_masks

class Experiment:
    def __init__(self, model, device=None):
        """Utility class to run evaluation experiments.

        Args:
            model: VAE model implementing `get_latent(x, label)` returning (mu, logvar, z)
            device: torch.device or None
        """
        self.model = model
        self.device = device if device is not None else torch.device("cpu")

    def parse_batch(self, batch):
        """Generic batch parser that supports (x,y) and (x,y,features) formats.

        Returns x, y, features, features_mask with tensors moved to `self.device`.
        """
        if isinstance(batch, (list, tuple)):
            if len(batch) == 4:
                x, y, features, features_mask = batch
            elif len(batch) == 3:
                x, y, features = batch
                features_mask = None
            elif len(batch) == 2:
                x, y = batch
                features = None
                features_mask = None
        else:
            x, y, features, features_mask = batch, None, None, None

        
        x = x.to(self.device)
        if y is not None:
            y = y.to(self.device)
        if features is not None and features.numel() > 0:
            features = features.to(self.device)
            features_mask = features_mask.to(self.device)
        else:
            features = None

        return x, y, features, features_mask

    def get_embeddings(self, dataloaders):
        """Extract latent embeddings for each DataLoader in a dict.

        Args:
            dataloaders: mapping name -> DataLoader
        Returns dict mapping name -> dict of numpy arrays.
        """
        results = {}

        for name, loader in dataloaders.items():
            mu_list, logvar_list, z_list, labels_list = [], [], [], []
            features_list, feat_mask_list = [],[]

            for batch in loader:
                x, y, features,features_mask = self.parse_batch(batch)
                mu, logvar, z = self.model.get_latent(x, label=y)

                mu_list.append(mu.cpu().numpy())
                logvar_list.append(logvar.cpu().numpy())
                z_list.append(z.cpu().numpy())
                if y is not None:
                    labels_list.append(y.cpu().numpy())
                if features is not None:
                    features_list.append(features.cpu().numpy())
                    feat_mask_list.append(features_mask.cpu().numpy())

            results[name] = {
                "mu": np.concatenate(mu_list, axis=0),
                "logvar": np.concatenate(logvar_list, axis=0),
                "z": np.concatenate(z_list, axis=0),
                "labels": np.concatenate(labels_list, axis=0) if labels_list else None,
                "features": np.concatenate(features_list, axis=0) if features_list else None,
                "features_mask": np.concatenate(feat_mask_list, axis=0) if features_list else None
            }
        return results

    def run(self, datasets,dataset_name,
            mig_bins=[10,20,30],
            batch_size=128, shuffle=False, save_dir="../results"):
        """Run full evaluation pipeline: dataloader -> embeddings -> metrics."""
        os.makedirs(save_dir, exist_ok=True)
        loaders = {dataset_name: DataLoader(datasets, batch_size=batch_size, shuffle=shuffle)}
        results = self.get_embeddings(loaders)

        
        eval_score = {}
        for name, res in results.items():
            z = res["mu"]
            labels = res["labels"]
            y = res["features"]
            y_mask = res["features_mask"]
            feature_names = datasets.datasets[0].feature_keys

            MIG_analyzer = MIGAnalyzer(feature_names=feature_names, min_samples=10000)
            R2_analyzer = R2Analyzer(feature_names=feature_names,  min_samples=10000, save_dir=save_dir)
            viz = Visualizer(feature_names=feature_names, embedding=z, labels=labels, save_dir=save_dir, dpi=200, palette="cividis")
            if y is not None:
                MIG_analyzer.MIG_bins(z, y, bins_list=mig_bins, y_mask=y_mask)
                mig, MIG_score, best_n_bins = MIG_analyzer.save_MIG_result(save_dir=save_dir, plot=True)

                R2_analyzer.compute_R2(z, y, y_mask=y_mask)
                top_pairs, sap_score = R2_analyzer.readable_SAP_save(top_k=3)
                R2_analyzer.plot_heatmap(prefix=f"R2_{name}_", figsize=(10, 6))
                viz.plot_scatter(features=y, y_mask=y_mask, top_pairs=top_pairs)
                viz.plot_latent_facetgrid(self.model, latent_range=np.linspace(-5, 5, 11), top_pairs=top_pairs)

                disent_score, comp_score, info_easy_score = R2_analyzer.compute_DCI()

                eval_score[name] = {
                    "MIG": mig,
                    "MIG_score": MIG_score,
                    "MIG_bins": best_n_bins,
                    "sap_score": sap_score,
                    "disent_score": disent_score,
                    "comp_score": comp_score,
                    "info_easy_score": info_easy_score,
                }
        flat_score = {}
        for ds_name, metrics in eval_score.items():
            for k, v in metrics.items():
                if isinstance(v, float):
                    v = round(v, 4)
                flat_score[f"{k}"] = v

        return flat_score
 
