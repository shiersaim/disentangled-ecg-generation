"""Train AnnealedVAE Stage-1 comparison models."""

from train_cli import parse_args


def main():
    args = parse_args("R3-C3 AnnealedVAE training", add_resume=True)
    if args.capacity_max is None:
        raise ValueError("--capacity-max is required; use run_vae_comparison.py for the full grid")
    from annealedVAE import AnnealedVAE
    from training_common import make_settings, prepare_data, train_standard_grid

    settings = make_settings(args)
    data = prepare_data(settings)
    steps = len(data["train_loader"]) * settings["epochs"]
    capacity = args.capacity_max
    grid = [{
        "coefficients": {"gamma": 100.0, "capacity_max": capacity, "capacity_steps": steps},
        "tag": f"Cmax{capacity:g}",
    }]
    train_standard_grid(
        "AnnealedVAE", AnnealedVAE, grid, settings, data, resume_dir=args.resume
    )


if __name__ == "__main__":
    main()
