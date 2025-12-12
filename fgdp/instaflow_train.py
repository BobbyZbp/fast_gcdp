import argparse
import torch
from instaflow_model import InstaFlowModel
from instaflow_trainer import InstaFlowTrainer


def load_dataset(path):
    data = torch.load(path, map_location="cpu")
    obs = data["obs"].float()
    act = data["actions"].float()
    return obs, act


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-dir", default="fgdp/fgdp_models")
    args = parser.parse_args()

    obs, act = load_dataset(args.dataset)
    print(f"Loaded dataset: obs={obs.shape}, act={act.shape}")

    model = InstaFlowModel(obs.shape[1], act.shape[1])
    trainer = InstaFlowTrainer(
        model, obs, act, device=args.device, batch_size=args.batch
    )
    trainer.train(args.epochs, args.save_dir, name="instaflow")


if __name__ == "__main__":
    main()
