# fgdp_eval_success.py
import torch
from fgd_model import FGDPModel

def main():
    model_path = "fgdp_models/fgdp_best.pth"
    print("Loading:", model_path)

    data = torch.load("fgdp_dataset.pt")
    obs = data["obs"][:1024]

    model = FGDPModel(obs_dim=19, act_dim=7)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    with torch.no_grad():
        dummy_noise = torch.zeros(1, 7)
        t = torch.zeros(1, dtype=torch.long)
        pred = model(obs[:1], dummy_noise, t)
        print("Sanity output:", pred)

if __name__ == "__main__":
    main()
