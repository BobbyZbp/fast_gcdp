# fgdp_eval_latency.py
import time
import torch
from fgd_model import FGDPModel

def main():
    model = FGDPModel(19, 7)
    model.load_state_dict(torch.load("fgdp_models/fgdp_best.pth"))
    model.eval()

    obs = torch.randn(1, 19)
    noisy = torch.randn(1, 7)
    t = torch.zeros(1, dtype=torch.long)

    t0 = time.time()
    for _ in range(200):
        model(obs, noisy, t)
    dt = (time.time() - t0) / 200

    print("Latency:", dt * 1000, "ms")

if __name__ == "__main__":
    main()
