import torch

def compute_global_mean_std(dataset, max_samples=None):
    """Compute global mean and std from a dataset.

    Args:
        dataset: dataset yielding signals where the first element is the signal
                 with shape [T, 1] or [T].
        max_samples: optional limit on number of samples to use.

    Returns:
        (mean, std) as Python floats.
    """
    values = []
    for i in range(len(dataset)):
        x, *_ = dataset[i]
        values.append(x.reshape(-1))
        if max_samples is not None and len(values) >= max_samples:
            break

    values = torch.cat(values)
    mean = values.mean()
    std = values.std()
    return mean.item(), std.item()


class GlobalZScore:

    def __init__(self, mean, std):
        self.mean = float(mean)
        self.std = float(std)

    def __call__(self, x):
        return (x - self.mean) / (self.std + 1e-8)
