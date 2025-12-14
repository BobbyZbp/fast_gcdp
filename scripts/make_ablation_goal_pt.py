import argparse, copy, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pt", required=True)
    ap.add_argument("--out_zerogoal", required=True)
    ap.add_argument("--out_shufflegoal", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    d = torch.load(args.in_pt, map_location="cpu")

    has_goal_state = "goal_state" in d
    has_goal_image = "goal_image" in d
    if (not has_goal_state) and (not has_goal_image):
        raise ValueError(f"No goal_state/goal_image in {args.in_pt}. keys={list(d.keys())}")

    # zero goal
    d0 = copy.deepcopy(d)
    if has_goal_state:
        d0["goal_state"] = torch.zeros_like(d0["goal_state"])
    if has_goal_image:
        d0["goal_image"] = torch.zeros_like(d0["goal_image"])
    torch.save(d0, args.out_zerogoal)
    print("[done] saved:", args.out_zerogoal)

    # shuffle goal (permute along sample dimension)
    ds = copy.deepcopy(d)
    N = ds["goal_state"].shape[0] if has_goal_state else ds["goal_image"].shape[0]
    perm = torch.randperm(N)
    if has_goal_state:
        ds["goal_state"] = ds["goal_state"][perm]
    if has_goal_image:
        ds["goal_image"] = ds["goal_image"][perm]
    torch.save(ds, args.out_shufflegoal)
    print("[done] saved:", args.out_shufflegoal)

    print("[info] has_goal_state:", has_goal_state, "has_goal_image:", has_goal_image)

if __name__ == "__main__":
    main()