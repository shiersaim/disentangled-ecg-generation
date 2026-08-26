"""ECG beat extraction and optional morphology-feature computation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import neurokit2 as nk
import numpy as np
import torch
import torch.nn.functional as F

from utils.tools import check_and_fix_waves


SUPPORTED_FEATURE_NAMES = tuple(
    f"{wave}_{measurement}"
    for measurement in ("height", "width", "angle")
    for wave in ("P", "Q", "R", "S", "T")
) + ("PR_interval", "ST_interval")

FeatureFunction = Callable[
    [torch.Tensor, int, dict[str, np.ndarray]],
    tuple[np.ndarray, np.ndarray],
]


class preprocess:
    """Extract peak-aligned ECG beats and requested morphology features.

    ``feature_names=None`` uses the complete built-in morphology schema. A
    caller may request any subset of the built-in names and may add new names
    through ``feature_functions``. Each custom function receives the cleaned
    ECG, sampling rate, and delineated waves, and returns ``(values, mask)``.
    """

    def __init__(
        self,
        onset: int,
        offset: int,
        orig_fs: int,
        target_fs: int,
        final_length: int | None = None,
        peak: str = "R",
        device: str | torch.device = "cpu",
        feature_names: Sequence[str] | None = None,
        feature_functions: Mapping[str, FeatureFunction] | None = None,
    ) -> None:
        if onset < 0 or offset <= 0 or orig_fs <= 0 or target_fs <= 0:
            raise ValueError("onset, offset, orig_fs, and target_fs must be positive")
        peak = peak.upper()
        if peak not in {"P", "Q", "R", "S", "T"}:
            raise ValueError("peak must be one of P, Q, R, S, or T")

        requested = tuple(SUPPORTED_FEATURE_NAMES if feature_names is None else feature_names)
        if len(requested) != len(set(requested)):
            raise ValueError("feature_names must not contain duplicates")
        self.feature_functions = dict(feature_functions or {})
        unknown = sorted(set(requested).difference(SUPPORTED_FEATURE_NAMES))
        missing_implementations = sorted(set(unknown).difference(self.feature_functions))
        if missing_implementations:
            raise ValueError(
                f"No implementation was provided for feature name(s): "
                f"{missing_implementations}. Pass a callable for each one in "
                "feature_functions, or use a built-in name."
            )
        unused_implementations = sorted(set(self.feature_functions).difference(requested))
        if unused_implementations:
            raise ValueError(
                "feature_functions contains names absent from feature_names: "
                f"{unused_implementations}"
            )
        non_callable = [name for name, func in self.feature_functions.items() if not callable(func)]
        if non_callable:
            raise TypeError(f"feature_functions must contain callables; invalid: {non_callable}")
        if peak != "R" and any(name in SUPPORTED_FEATURE_NAMES for name in requested):
            raise NotImplementedError(
                "Morphology features are defined relative to R peaks. "
                "Use peak='R', or pass feature_names=() when only non-R beat segmentation is needed."
            )

        self.orig_fs = orig_fs
        self.target_fs = target_fs
        self.peak = peak
        self.device = torch.device(device)
        self.onset_samples = int(onset * orig_fs / 1000)
        self.offset_samples = int(offset * orig_fs / 1000)
        self.window_length = self.onset_samples + self.offset_samples
        self.final_length = final_length or self.window_length
        if self.final_length <= 0:
            raise ValueError("final_length must be positive")
        self.feature_names = requested

    def clean(self, ecg_signal: np.ndarray, sampling_rate: int) -> torch.Tensor:
        """Clean a one-dimensional ECG signal with NeuroKit2."""
        cleaned = nk.ecg_clean(ecg_signal, sampling_rate=sampling_rate)
        return torch.as_tensor(cleaned.copy(), dtype=torch.float32, device=self.device)

    @staticmethod
    def _as_1d_numpy(data: torch.Tensor | np.ndarray) -> np.ndarray:
        array = torch.as_tensor(data).detach().cpu().numpy().squeeze()
        if array.ndim != 1:
            raise ValueError(f"Expected a single ECG trace, got shape {array.shape}")
        return np.asarray(array, dtype=np.float64)

    def _r_peaks(
        self, ecg_signal: torch.Tensor, sampling_rate: int, rpeaks: Sequence[int] | None
    ) -> np.ndarray:
        if rpeaks is not None:
            return np.asarray(rpeaks, dtype=np.int64)
        _, detected = nk.ecg_peaks(ecg_signal.cpu().numpy(), sampling_rate=sampling_rate)
        return np.asarray(detected["ECG_R_Peaks"], dtype=np.int64)

    def _segment_peaks(
        self, ecg_signal: torch.Tensor, sampling_rate: int, rpeaks: np.ndarray
    ) -> np.ndarray:
        if self.peak == "R":
            return rpeaks
        _, waves = nk.ecg_delineate(
            ecg_signal.cpu().numpy(),
            {"ECG_R_Peaks": rpeaks},
            sampling_rate=sampling_rate,
            method="peak",
        )
        return np.flatnonzero(np.asarray(waves[f"ECG_{self.peak}_Peaks"]) == 1)

    def _empty_features(self, n_beats: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        return (
            {name: np.full(n_beats, np.nan, dtype=float) for name in self.feature_names},
            {name: np.zeros(n_beats, dtype=bool) for name in self.feature_names},
        )

    def extract_features(
        self, ecg_signal: torch.Tensor, sampling_rate: int, rpeaks: np.ndarray
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Compute the requested features from R-peak-aligned delineations."""
        if len(rpeaks) < 2:
            return self._empty_features(0)
        try:
            _, waves = nk.ecg_delineate(
                ecg_signal.cpu().numpy(),
                {"ECG_R_Peaks": rpeaks},
                sampling_rate=sampling_rate,
                method="dwt",
            )
        except Exception:
            return self._empty_features(0)

        waves, _, _ = check_and_fix_waves(waves, dtype=float)
        waves["ECG_R_Peaks"] = np.asarray(rpeaks, dtype=float)
        n_beats = len(rpeaks)
        features, valid_masks = self._empty_features(n_beats)

        def store(name: str, values: np.ndarray, valid: np.ndarray) -> None:
            if name in features:
                features[name] = values
                valid_masks[name] = valid

        def morphology(
            peaks: np.ndarray, onsets: np.ndarray, offsets: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            peak_valid = ~np.isnan(peaks)
            width_valid = ~(np.isnan(onsets) | np.isnan(offsets))
            heights = np.full(n_beats, np.nan, dtype=float)
            heights[peak_valid] = ecg_signal[peaks[peak_valid].astype(int)].cpu().numpy()
            widths = np.full(n_beats, np.nan, dtype=float)
            widths[width_valid] = (offsets[width_valid] - onsets[width_valid]) / sampling_rate
            angle_valid = width_valid & (widths != 0) & ~np.isnan(heights)
            angles = np.full(n_beats, np.nan, dtype=float)
            angles[angle_valid] = np.arctan2(heights[angle_valid], widths[angle_valid])
            return heights, widths, angles, peak_valid, width_valid, angle_valid

        for wave in ("P", "R", "T"):
            peaks = waves.get(f"ECG_{wave}_Peaks")
            onsets = waves.get(f"ECG_{wave}_Onsets")
            offsets = waves.get(f"ECG_{wave}_Offsets")
            if peaks is None or onsets is None or offsets is None:
                continue
            height, width, angle, peak_ok, width_ok, angle_ok = morphology(peaks, onsets, offsets)
            store(f"{wave}_height", height, peak_ok)
            store(f"{wave}_width", width, width_ok)
            store(f"{wave}_angle", angle, angle_ok)

        r = waves["ECG_R_Peaks"]
        for wave, onsets, offsets in (
            ("Q", waves.get("ECG_Q_Peaks"), r),
            ("S", r, waves.get("ECG_S_Peaks")),
        ):
            peaks = waves.get(f"ECG_{wave}_Peaks")
            if peaks is None or onsets is None or offsets is None:
                continue
            height, width, angle, peak_ok, width_ok, angle_ok = morphology(peaks, onsets, offsets)
            store(f"{wave}_height", height, peak_ok)
            store(f"{wave}_width", width, width_ok)
            store(f"{wave}_angle", angle, angle_ok)

        p_onsets = waves.get("ECG_P_Onsets")
        if p_onsets is not None:
            valid = ~(np.isnan(p_onsets) | np.isnan(r))
            values = np.full(n_beats, np.nan, dtype=float)
            values[valid] = (r[valid] - p_onsets[valid]) / sampling_rate
            store("PR_interval", values, valid)
        s_peaks, t_peaks = waves.get("ECG_S_Peaks"), waves.get("ECG_T_Peaks")
        if s_peaks is not None and t_peaks is not None:
            valid = ~(np.isnan(s_peaks) | np.isnan(t_peaks))
            values = np.full(n_beats, np.nan, dtype=float)
            values[valid] = (t_peaks[valid] - s_peaks[valid]) / sampling_rate
            store("ST_interval", values, valid)

        for name, function in self.feature_functions.items():
            result = function(ecg_signal, sampling_rate, waves)
            if not isinstance(result, tuple) or len(result) != 2:
                raise TypeError(
                    f"Custom feature '{name}' must return a (values, valid_mask) tuple"
                )
            values, valid = (np.asarray(item) for item in result)
            if values.shape != (n_beats,) or valid.shape != (n_beats,):
                raise ValueError(
                    f"Custom feature '{name}' returned values={values.shape} and "
                    f"valid_mask={valid.shape}; both must have shape ({n_beats},)"
                )
            features[name] = values.astype(float, copy=False)
            valid_masks[name] = valid.astype(bool, copy=False)
        return features, valid_masks

    def preprocess(
        self,
        data: torch.Tensor | np.ndarray,
        rpeaks: Sequence[int] | None = None,
        random_shift: bool = False,
    ) -> tuple[torch.Tensor, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return resampled peak-aligned beats, a valid-peak mask, and features."""
        ecg_clean = self.clean(self._as_1d_numpy(data), self.orig_fs)
        r_peaks = self._r_peaks(ecg_clean, self.orig_fs, rpeaks)
        segment_peaks = self._segment_peaks(ecg_clean, self.orig_fs, r_peaks)
        starts = segment_peaks - self.onset_samples
        if random_shift:
            starts = starts + np.random.randint(-10, 11, size=len(starts))
        valid = (starts >= 0) & (starts + self.window_length < len(ecg_clean))
        starts = starts[valid]
        kept_r_peaks = r_peaks[valid] if self.peak == "R" else r_peaks

        segments = [
            F.interpolate(
                ecg_clean[start : start + self.window_length][None, None, :],
                size=self.final_length,
                mode="linear",
                align_corners=False,
            ).squeeze(0).T
            for start in starts
        ]
        beat_tensor = (
            torch.stack(segments)
            if segments
            else torch.empty(0, self.final_length, 1, device=self.device)
        )
        features, valid_masks = self.extract_features(ecg_clean, self.orig_fs, kept_r_peaks)
        return beat_tensor, valid, features, valid_masks
