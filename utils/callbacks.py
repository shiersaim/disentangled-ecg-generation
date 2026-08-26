"""Training callback utilities.

Includes callback classes for scheduling weights, early stopping, LR
reduction, model checkpointing, CSV logging, and reconstruction plotting.
"""
import csv
import os
import torch
from tqdm import tqdm

class Callback:
    """Base callback class."""
    def on_epoch_begin(self, epoch, model): pass
    def on_epoch_end(self, epoch, model, metrics): pass
    def on_train_end(self, model):pass

class WeightScheduler(Callback):
    """Callback to schedule VAE loss component weights over training.

    KL, TC, MI and DW-KL weights can be ramped up over configurable epochs.
    """
    def __init__(self,
                 
                 max_mi=0.2,
                 max_tc=0.8, tc_mi_start_epoch=20, tc_mi_ramp_epochs=80,
                 max_dwkl=0.2,
                 mode="linear"):

        self.max_mi = max_mi
        self.max_tc = max_tc
        self.tc_mi_start_epoch = tc_mi_start_epoch
        self.tc_mi_ramp_epochs = tc_mi_ramp_epochs
        self.max_dwkl = max_dwkl

        self.mode = mode

    def on_epoch_begin(self, epoch, model=None):
        """Update model coefficients at the start of each epoch."""
        if epoch < self.tc_mi_start_epoch:
            mi_w, tc_w = 0.0, 0.0
        else:
            progress = min(1.0, (epoch - self.tc_mi_start_epoch) / self.tc_mi_ramp_epochs)
            mi_w = self.max_mi * progress
            tc_w = self.max_tc * progress

        dwkl_w = self.max_dwkl

        new_coeff = {"mi": mi_w, "tc": tc_w, "dw_kl": dwkl_w}

        if hasattr(model, "coefficients"):
            model.coefficients.update(new_coeff)

class CollapseCallback(Callback):
    """Callback to prevent posterior collapse based on MI monitoring.

    If MI increases compared to the previous epoch, the decoder parameters
    are frozen (aggressive encoder training). Otherwise the decoder is
    unfrozen.
    """

    def __init__(self, monitor='val_loss', aggressive=True):
        super().__init__()
        self.aggressive = aggressive
        self.monitor = monitor
        self.last_mi = -float("inf")

    def on_epoch_end(self, epoch, model, metrics):
        mi = metrics.get(self.monitor, None)
        if mi is None:
            print(f"[CollapseCallback] Warning: metrics['{self.monitor}'] not provided; skipping callback")
            return

        aggressive = mi >= self.last_mi

        if self.aggressive:
            if aggressive:
                tqdm.write(f"[Callback] epoch={epoch}| MI={mi:.4f}, last={self.last_mi:.4f}, aggressive={aggressive}")
                for p in model.decoder.parameters():
                    p.requires_grad = False
            else:
                for p in model.decoder.parameters():
                    p.requires_grad = True

        self.last_mi = mi

class CSVLogger(Callback):
    """Log training/validation metrics to a CSV file each epoch."""
    def __init__(self, path, optimizer=None, weight_scheduler=None):
        self.path = path
        self.optimizer = optimizer
        self.keys_written = False

    def on_epoch_end(self, epoch, model, metrics):
        metrics['epoch'] = epoch

        if self.optimizer is not None:
            current_lr = self.optimizer.param_groups[0]['lr']
            metrics['lr'] = current_lr

        if hasattr(model, "coefficients") and isinstance(model.coefficients, dict):
            for key, value in model.coefficients.items():
                metrics[f"w_{key}"] = float(value) if not isinstance(value, (float, int)) else value

        if not self.keys_written:
            self.keys = list(metrics.keys())
            with open(self.path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.keys)
                writer.writeheader()
            self.keys_written = True

        with open(self.path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.keys)
            writer.writerow(metrics)

class EarlyStopping(Callback):
    """Stop training early if a monitored metric does not improve."""
    def __init__(self, patience=10, monitor='val_loss', min_delta=0.0):
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self.best = float('inf')
        self.wait = 0
        self.stop_training = False

    def on_epoch_end(self, epoch, model, metrics):
        current = metrics.get(self.monitor)
        if current is None:
            return
        if current + self.min_delta < self.best:
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"Early stopping at epoch {epoch+1}")
                self.stop_training = True

class ReduceLROnPlateau(Callback):
    """Reduce optimizer LR when a monitored metric has stopped improving."""
    def __init__(self, optimizer, factor=0.5, patience=5, min_lr=1e-6, monitor='val_loss'):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.monitor = monitor
        self.best = float('inf')
        self.wait = 0

    def on_epoch_end(self, epoch, model, metrics):
        current = metrics.get(self.monitor)
        if current is None:
            return
        if current < self.best:
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                for param_group in self.optimizer.param_groups:
                    old_lr = param_group['lr']
                    new_lr = max(old_lr * self.factor, self.min_lr)
                    param_group['lr'] = new_lr
                tqdm.write(f"[Callback] epoch={epoch+1}, Reducing LR to {new_lr}")
                self.wait = 0

class ModelCheckpoint(Callback):
    """Model checkpointing callback.

    If `monitor` is provided, the callback can save only the best model
    when `save_best_only=True`. If `monitor` is None, the final model state
    is saved at training end.
    """
    def __init__(self, filepath, monitor, save_best_only=True):
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.best = float('inf')
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.last_model_state = None

    def on_epoch_end(self, epoch, model, metrics):
        if self.monitor is None:
            self.last_model_state = model.state_dict()
            return

        current = metrics.get(self.monitor)
        if current is None:
            return

        if self.save_best_only:
            if current < self.best:
                self.best = current
                torch.save(model.state_dict(), self.filepath)
                tqdm.write(f"[Callback] epoch={epoch+1}, Saved best model")
        else:
            torch.save(model.state_dict(), self.filepath)
            tqdm.write(f"[Callback] epoch={epoch+1}, Saved model (not best only)")

    def on_train_end(self, model):
        """Called at training end by the trainer."""
        if self.monitor is None:
            torch.save(model.state_dict(), self.filepath)
            tqdm.write("[Callback] Training finished. Saved final model (no monitor mode).")
        else:
            tqdm.write("[Callback] Training finished. Best model already saved.")


class ReconstructionPlot(Callback):
    """Random reconstruction visualization saved as images."""
    def __init__(self, dataset, path, period=10, num_samples=5, label_use='no'):
        self.dataset = dataset
        self.label_use = label_use
        self.path = path
        self.period = period
        self.num_samples = num_samples
        os.makedirs(path, exist_ok=True)

    def on_epoch_end(self, epoch, model, metrics):
        if (epoch + 1) % self.period != 0:
            return
        model.eval()
        import matplotlib.pyplot as plt
        import torch
        with torch.no_grad():
            idx = torch.randint(0, len(self.dataset), (self.num_samples,))
            plt.figure(figsize=(12, 3 * self.num_samples))
            for i, sample_idx in enumerate(idx):
                x = self.dataset[sample_idx]
                x_signal = x[0].unsqueeze(0).to(next(model.parameters()).device)
                if self.label_use == 'yes':
                    x_label = x[1].unsqueeze(0).to(next(model.parameters()).device)
                    recon, _, _, _ = model(x_signal, label=x_label)
                else:
                    recon, _, _, _ = model(x_signal, label=None)

                ax = plt.subplot(self.num_samples, 1, i + 1)
                ax.plot(x_signal[0].cpu(), label='Original')
                ax.plot(recon[0].cpu(), label='Reconstructed')
                ax.set_title(f'Sample {sample_idx}')
                ax.legend()
                ax.grid(True)

            plt.tight_layout()
            plt.savefig(os.path.join(self.path, f'recon_epoch{epoch + 1}.png'))
            plt.close()


