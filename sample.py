"""Generation and completion share one procedure. --observed marks the observed modalities;
all zeros gives unconditional generation, where the data only supply the shape and the spacing."""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from anysyn.codec import MaisiCodec
from anysyn.data import TupleDataset
from anysyn.model import AnySyn
from anysyn.sampling import sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", help="checkpoint written by train.py")
    p.add_argument("--weights", help="folder of released weights, e.g. mrrate/ of the Hugging Face repository")
    p.add_argument("--pretrained", help="MAISI-v2 weights of the backbone; needed with --weights")
    p.add_argument("--data", required=True)
    p.add_argument("--observed", type=int, nargs="+", required=True, help="one 0/1 flag per modality")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=0.2)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--autoencoder", help="MAISI autoencoder weights; decodes the output to volumes")
    p.add_argument("--volumes", help="real volumes (N, M, D, H, W) in [-1, 1], in the order of --data; "
                                     "with --autoencoder they give the observed modalities of the output")
    args = p.parse_args()
    if (args.ckpt is None) == (args.weights is None):
        p.error("give either --ckpt or --weights")
    if args.weights and not args.pretrained:
        p.error("--weights needs --pretrained")
    generated = [m for m, o in enumerate(args.observed) if not o]
    if args.autoencoder and not args.volumes and len(generated) < len(args.observed):
        p.error("completion with --autoencoder needs --volumes for the observed modalities")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.weights:
        model = AnySyn.from_release(args.weights, args.pretrained).to(device)
    else:
        model = AnySyn.load_from_checkpoint(args.ckpt, map_location="cpu", pretrained=None).to(device)
    data = TupleDataset(args.data)
    out = []
    for i, batch in enumerate(DataLoader(Subset(data, range(min(args.n, len(data)))), args.batch)):
        out.append(sample(model, batch["z"], args.observed, batch.get("spacing"), steps=args.steps,
                          guidance=args.guidance, repeats=args.repeats, seed=args.seed + i))
    out = torch.cat(out)
    if args.autoencoder:
        codec = MaisiCodec(args.autoencoder, device)
        if len(generated) == len(args.observed):
            out = codec.decode(out)
        else:  # decode the generated modalities and combine them with the observed volumes
            volumes = torch.from_numpy(np.load(args.volumes, mmap_mode="r")[:len(out)].astype(np.float32))
            if generated:
                volumes[:, generated] = codec.decode(out[:, generated])
            out = volumes
    np.save(args.out, out.numpy())


if __name__ == "__main__":
    main()
