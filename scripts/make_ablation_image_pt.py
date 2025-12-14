import argparse, copy, torch

def is_img(v):
    return torch.is_tensor(v) and v.ndim == 4 and (v.shape[-1]==3 or v.shape[1]==3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pt", required=True)
    ap.add_argument("--out_zeroimg", required=True)
    ap.add_argument("--out_shuffleimg", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    d = torch.load(args.in_pt, map_location="cpu")

    img_keys = [k for k,v in d.items() if is_img(v)]
    assert len(img_keys) > 0, f"no image keys found in {args.in_pt}. keys={list(d.keys())}"
    print("[info] image keys:", img_keys)

    d0 = copy.deepcopy(d)
    for k in img_keys:
        d0[k] = torch.zeros_like(d0[k])
    torch.save(d0, args.out_zeroimg)
    print("[done] saved:", args.out_zeroimg)

    ds = copy.deepcopy(d)
    N = ds[img_keys[0]].shape[0]
    perm = torch.randperm(N)
    for k in img_keys:
        ds[k] = ds[k][perm]
    torch.save(ds, args.out_shuffleimg)
    print("[done] saved:", args.out_shuffleimg)

if __name__ == "__main__":
    main()