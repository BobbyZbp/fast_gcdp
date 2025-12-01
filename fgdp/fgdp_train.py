# fgdp_train.py
import argparse
import torch
from fgd_model import FGDPModel
from fgd_trainer import FGDPTrainer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="fgdp_dataset.pt")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--timesteps", type=int, default=64)
    parser.add_argument("--save-dir", type=str, default="fgdp_models")
    args = parser.parse_args()

    print("Loading:", args.dataset)
    data = torch.load(args.dataset)
    obs = data["obs"]
    act = data["act"]

    model = FGDPModel(obs_dim=obs.shape[1], act_dim=act.shape[1])
    trainer = FGDPTrainer(
        model=model,
        obs=obs, act=act,
        batch_size=args.batch_size,
        timesteps=args.timesteps,
        device="cpu"
    )

    trainer.train(args.epochs, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
