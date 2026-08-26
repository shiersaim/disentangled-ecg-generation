import os, torch, numpy as np, pandas as pd
import ast
from torch.utils.data import Dataset, ConcatDataset
from utils.globalZS import GlobalZScore

def load_datasets(dataset_list, use='train', split_frac=0.8, transform=None,label_use='no'):
    datasets = []
    for path in dataset_list:
        if "mit" in path.lower():
            datasets.append(MITDataset(path, use=use, split_frac=split_frac, transform=transform,label_use=label_use))
        elif "ptbxl" in path.lower():
            datasets.append(PTBXLDataset(path, use=use, transform=transform,label_use=label_use))
        elif "syn" in path.lower():
            datasets.append(SYNDataset(path, use=use, transform=transform, label_use=label_use))
        else:
            raise ValueError(f"Unknown dataset path: {path}")

    return ConcatDataset(datasets),datasets[0].transform


class ECGBaseDataset(Dataset):
    """Common ECG dataset base class.

    Supports loading signals from *_segments.pt, labels from label or metadata,
    *_features.pt loading in eval mode, and transform / label_map / one-hot output.
    """

    def __init__(self,root_dir, record_names=None,transform=None,
                label_map=None,label_use='no',
                use='train',load_features=False):

        self.root_dir = root_dir
        self.transform = transform
        self.label_use = label_use
        self.use = use
        self.label_is_placeholder = False

        self.num_classes = 6

        if record_names is None:
            record_names = [
                f.split("_segments.pt")[0]
                for f in os.listdir(root_dir)
                if f.endswith("_segments.pt")
            ]
        self.record_names = record_names

        self.segments, self.labels = [], []
        self.features, self.features_mask = [], []
        feature_keys, feature_list, mask_list = None, [], []
        all_labels = []

        for rec in self.record_names:
            seg_path = os.path.join(root_dir, f"{rec}_segments.pt")
            if not os.path.exists(seg_path):
                print(f"Warning: file not found {seg_path}, skipping")
                continue
            segs = torch.load(seg_path, map_location="cpu")

            if self.label_use == 'yes':
                labs = self._load_labels(rec, segs)
                if labs is None:
                    continue
            self.segments.append(segs)
            if self.use == 'eval':
                feat_matrix, mask_matrix, feature_keys = self._load_features(
                    rec, feature_keys=feature_keys, n_segments=segs.shape[0])
                if feat_matrix is None or mask_matrix is None:
                    self.segments.pop()
                    if self.label_use == 'yes':
                        pass
                    continue
                feature_list.append(feat_matrix)
                mask_list.append(mask_matrix)

            if self.label_use == 'yes':
                if not self.label_is_placeholder:
                    mask = labs.sum(dim=1) > 0
                    self.segments[-1] = self.segments[-1][mask]
                    labs = labs[mask]
                    if self.use == 'eval':
                        feature_list[-1] = feature_list[-1][mask]
                        mask_list[-1] = mask_list[-1][mask]
                all_labels.extend(labs)

        self.features = torch.cat(feature_list, dim=0) if len(feature_list) > 0 else None
        self.features_mask = torch.cat(mask_list, dim=0) if len(mask_list) > 0 else None
        self.feature_keys = feature_keys

        self.segments = torch.cat(self.segments, dim=0)
        if self.label_use == 'yes':
            self.labels = torch.stack(all_labels, dim=0)


    def subset_by_label(self, label_idx):
        """Return all samples whose given label index is active."""
        if self.labels is None:
            raise RuntimeError("Labels not loaded, label_use must be 'yes'")
        mask = self.labels[:, label_idx] == 1
        indices = mask.nonzero(as_tuple=True)[0]
        return torch.utils.data.Subset(self, indices)

    def subset_by_label_onehot(self, label_idx):
        """Return samples where the given label is active and the label is one-hot."""
        if self.labels is None:
            raise RuntimeError("Labels not loaded, label_use must be 'yes'")
        label_sum = self.labels.sum(dim=1)
        mask = (self.labels[:, label_idx] == 1) & (label_sum == 1)
        indices = mask.nonzero(as_tuple=True)[0]
        return torch.utils.data.Subset(self, indices)

    def _load_labels(self, rec, segs):
        """Subclasses must implement this method."""
        raise NotImplementedError("Subclasses must implement _load_labels()")
    def _load_features(self, rec):
        """Subclasses must implement this method and return (feature_matrix, mask_matrix).

        If a record has no features, it may return (None, None).
        """
        raise NotImplementedError("Subclasses must implement _load_features()")

    def __len__(self):
        return len(self.segments)
    def __getitem__(self, idx):
        x = self.segments[idx]

        if self.label_use == 'yes' and len(self.labels) > 0:
            y = self.labels[idx]
        else:
            y = torch.empty(0)

        feat = self.features[idx] if self.features is not None else None
        feat_mask = self.features_mask[idx] if self.features_mask is not None else None

        if self.transform:
            x = self.transform(x)

        return x, y, (feat if feat is not None else torch.empty(0)), (
            feat_mask if feat_mask is not None else torch.empty(0))

class MITDataset(ECGBaseDataset):
    def __init__(self, root_dir, use="train", split_frac=0.8, transform=None,label_use='no'):
        pt_files = [f.split("_segments.pt")[0] for f in os.listdir(root_dir) if f.endswith("_segments.pt")]
        split_idx = int(len(pt_files) * split_frac)
        if use == "train":
            records = pt_files[:split_idx]
        elif use == "test":
            records = pt_files[split_idx:]
        elif use == "eval":
            records = pt_files[split_idx:]
        super().__init__(root_dir, record_names=records, transform=transform, use=use,label_use=label_use)

    def _load_labels(self, rec, segs):
        """Load MIT labels from the CSV file for each record."""
        lab_path = os.path.join(self.root_dir, f"{rec}_labels.csv")
        if not os.path.exists(lab_path):
            raise FileNotFoundError(f"Label file not found: {lab_path}")
        labs = pd.read_csv(lab_path, header=None).iloc[:,0]

        mapping = {"N": 0, "L": 4, "R": 4, "V": 5}
        # L (LBBB) and R (RBBB) are both mapped to class 4 (CD),
        # consistent with the PTB-XL diagnostic superclass convention
        mapped = labs.map(mapping).fillna(-1).astype(int).values

        one_hot = np.zeros((len(mapped), self.num_classes), dtype=np.float32)
        valid_idx = mapped >= 0
        one_hot[np.arange(len(mapped))[valid_idx], mapped[valid_idx]] = 1.0

        return torch.tensor(one_hot)

    def _load_features(self, rec,feature_keys,n_segments):
        """Load MIT features from the matching .pt files."""
        feat_path = os.path.join(self.root_dir, f"{rec}_features.pt")
        mask_path = os.path.join(self.root_dir, f"{rec}_valid_mask.pt")

        if not os.path.exists(feat_path) or not os.path.exists(mask_path):
            print(f"[Warning] Features or mask not found for record: {rec}")
            return None, None, feature_keys

        feat_dict = torch.load(feat_path, map_location="cpu")
        mask_dict = torch.load(mask_path, map_location="cpu")

        if feature_keys is None:
            feature_keys = sorted(feat_dict.keys())
        else:
            missing = [k for k in feature_keys if k not in feat_dict]
            if len(missing) > 0:
                print(f"[Warning] Missing keys {missing} in record {rec}, skipping")
                return None, None, feature_keys

        feat_cols = []
        mask_cols = []
        for k in feature_keys:
            v = feat_dict[k]
            m = mask_dict[k]
            if len(v) != n_segments:
                print(f"[Warning] Length mismatch in {rec}: key={k}, len={len(v)}, expected={n_segments}")
                return None, None, feature_keys
            feat_cols.append(v.float())
            mask_cols.append(m.bool())
        feat_matrix = torch.stack(feat_cols, dim=0).t()
        mask_matrix = torch.stack(mask_cols, dim=0).t()

        return feat_matrix, mask_matrix, feature_keys

class PTBXLDataset(ECGBaseDataset):
    def __init__(self, root_dir, use="train", transform=None,label_use='no'):
        db_path = os.path.join(root_dir, "ptbxl_database.csv")
        df = pd.read_csv(db_path)
        if use == "train":
            subset = df[df["strat_fold"].between(1, 8)]
        elif use == "test":
            subset = df[df["strat_fold"] == 9]
        elif use == "eval":
            subset = df[df["strat_fold"] == 10]
        records = [f"ecg_{int(rid)}" for rid in subset["ecg_id"].tolist()]

        meta_path = os.path.join(root_dir, "segments_metadata.csv")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        self.metadata_df = pd.read_csv(meta_path)

        super().__init__(root_dir, record_names=records, transform=transform, use=use,label_use=label_use)

    def _load_labels(self, rec, segs):
        """Load PTBXL labels from metadata."""
        self.diag_map = {
            'NORM': 0,
            'STTC': 1,
            'MI': 2,
            'HYP': 3,
            'CD': 4}
        self.beat_map = {i: i for i in range(1, 6)}
        label_str = self.metadata_df.loc[
            self.metadata_df["ecg_id"] == int(rec.split('_')[-1]), "label"
        ].values[0]

        try:
            label_list = ast.literal_eval(label_str)
        except Exception:
            label_list = []
        final_labels_idx = [
                               self.diag_map[item] for item in label_list
                               if isinstance(item, str) and item in self.diag_map
                           ] + [
                               self.beat_map[item] for item in label_list
                               if isinstance(item, int) and item in self.beat_map
                           ]
        if not final_labels_idx and 0 in label_list:
            final_labels_idx = [0]
        final_labels_idx = list(set(final_labels_idx))
        multi_hot = torch.zeros(self.num_classes, dtype=torch.float32)
        if final_labels_idx:
            multi_hot[final_labels_idx] = 1
        return multi_hot.unsqueeze(0).repeat(len(segs), 1)

    def _load_features(self, rec,feature_keys,n_segments):
        """Load PTBXL features from the matching .pt files."""
        feat_path = os.path.join(self.root_dir, f"{rec}_features.pt")
        mask_path = os.path.join(self.root_dir, f"{rec}_valid_mask.pt")

        if not os.path.exists(feat_path) or not os.path.exists(mask_path):
            print(f"[Warning] Features or mask not found for record: {rec}")
            return None, None, feature_keys

        feat_dict = torch.load(feat_path, map_location="cpu")
        mask_dict = torch.load(mask_path, map_location="cpu")

        if feature_keys is None:
            feature_keys = sorted(feat_dict.keys())
        else:
            missing = [k for k in feature_keys if k not in feat_dict]
            if len(missing) > 0:
                print(f"[Warning] Missing keys {missing} in record {rec}, skipping")
                return None, None, feature_keys

        feat_cols = []
        mask_cols = []
        for k in feature_keys:
            v = feat_dict[k]
            m = mask_dict[k]
            if len(v) != n_segments:
                print(f"[Warning] Length mismatch in {rec}: key={k}, len={len(v)}, expected={n_segments}")
                return None, None, feature_keys
            feat_cols.append(v.float())
            mask_cols.append(m.bool())
        feat_matrix = torch.stack(feat_cols, dim=0).t()
        mask_matrix = torch.stack(mask_cols, dim=0).t()

        return feat_matrix, mask_matrix, feature_keys

class SYNDataset(ECGBaseDataset):
    def __init__(self, root_dir, use="train", split_frac=0.8, transform=None,label_use='no'):
        self.label_is_placeholder = True
        pt_files = [f.split("_segments.pt")[0] for f in os.listdir(root_dir) if f.endswith("_segments.pt")]
        split_idx = int(len(pt_files) * split_frac)
        if use == "train":
            records = pt_files[:split_idx]
        elif use == "test":
            records = pt_files[split_idx:]
        elif use == "eval":
            records = pt_files[split_idx:]

            feat_path = os.path.join(root_dir, "metadata.csv")
            if not os.path.exists(feat_path):
                raise FileNotFoundError(f"Feature file not found: {feat_path}")
            self.features_df = pd.read_csv(feat_path)

        super().__init__(root_dir, record_names=records, transform=transform, use=use,label_use=label_use)

    def _load_labels(self, rec, segs):
        multi_hot = torch.zeros(self.num_classes, dtype=torch.float32)
        return multi_hot.unsqueeze(0).repeat(len(segs), 1)

    def _load_features(self, rec, feature_keys,n_segments):
        """Load SYN features from metadata.csv."""
        df = self.features_df
        ecg_id = int(rec.split('_')[-1])
        row = df.loc[df["index"] == ecg_id]

        all_feature_cols = [
            "p_height", "q_height", "r_height", "s_height", "t_height",
            "p_angle", "q_angle", "r_angle", "s_angle", "t_angle",
            "p_width", "q_width", "r_width", "s_width", "t_width",
        ]
        if feature_keys is None:
            feature_keys = all_feature_cols

        missing_cols = [c for c in feature_keys if c not in df.columns]
        if len(missing_cols) > 0:
            raise KeyError(f"Missing feature columns in metadata.csv: {missing_cols}")

        feat_values = torch.tensor(row[feature_keys].values.squeeze(), dtype=torch.float32)

        feat_matrix = feat_values.repeat(n_segments, 1)
        mask_matrix = torch.ones_like(feat_matrix, dtype=torch.bool)

        return feat_matrix, mask_matrix, feature_keys
