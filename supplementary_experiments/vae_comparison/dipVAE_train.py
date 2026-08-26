"""Train DIP-VAE-II Stage-1 comparison models."""

from train_cli import parse_args


def main():
    args = parse_args("R3-C3 DIP-VAE training", add_resume=True)
    if args.lambda_value is None:
        raise ValueError("--lambda-value is required; use run_vae_comparison.py for the full grid")
    from dipVAE import DIPVAE
    from training_common import make_settings, prepare_data, train_standard_grid

    settings = make_settings(args)
    data = prepare_data(settings)
    value = args.lambda_value
    grid = [{
        "coefficients": {"dip_type": "ii", "lambda_od": value, "lambda_d": value},
        "tag": f"od{value:g}_d{value:g}",
    }]
    train_standard_grid(
        "DIPVAE", DIPVAE, grid, settings, data, resume_dir=args.resume
    )


if __name__ == "__main__":
    main()
