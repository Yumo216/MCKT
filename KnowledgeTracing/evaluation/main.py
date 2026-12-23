"""Train MCKT or MKT from scratch on student histories."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.dataloader import getDataLoader, getDatasetPaths
from KnowledgeTracing.evaluation.eval import evaluate, fit
from KnowledgeTracing.model.BiMamba4KT import BiMamba4KT
from KnowledgeTracing.model.MambaCont import MambaCont
from content.Content_Embedder import load_content


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=C.DATASET,
                        choices=["ASSIST09", "ASSIST17", "EdNet", "XES3G5M", "Junyi", "POJ"])
    parser.add_argument("--model", choices=["mkt", "mckt"])
    parser.add_argument("--train", type=Path, help="Training/validation pool, paired with --test")
    parser.add_argument("--test", type=Path, help="Separate held-out student histories")
    parser.add_argument("--data", type=Path, help="Full student file to split 80/20 and then 90/10")
    parser.add_argument("--train-ids", type=Path, help="Student IDs for --train or --data")
    parser.add_argument("--test-ids", type=Path, help="Student IDs for --test")
    parser.add_argument("--num-questions", type=int)
    parser.add_argument("--id-base", type=int, choices=[0, 1], help="First raw exercise ID")
    parser.add_argument("--content", type=Path, help="Frozen embeddings keyed by raw exercise ID")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    parser.add_argument("--max-step", type=int, default=C.MAX_STEP)
    parser.add_argument("--layers", type=int, default=C.MAM_LAYERS)
    parser.add_argument("--epochs", type=int, default=C.EPOCH)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--split-seed", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, help="New path for the best model")
    args = parser.parse_args(argv)
    if args.data and (args.train or args.test or args.test_ids):
        parser.error("--data uses an internal test split. Supply only --train-ids with it.")
    if bool(args.train) != bool(args.test):
        parser.error("Supply both --train and --test, or use --data")
    if args.data:
        args.train = args.data
    elif args.train is None:
        if args.dataset not in C.question:
            parser.error("Supply --data or --train and --test for this dataset")
        args.train, args.test = getDatasetPaths(args.dataset)
    if args.num_questions is None:
        args.num_questions = C.question.get(args.dataset)
    if args.id_base is None:
        args.id_base = {"XES3G5M": 0, "ASSIST17": 1}.get(args.dataset)
    if args.num_questions is None or args.id_base is None:
        parser.error("Supply --num-questions and --id-base for this dataset")
    if args.model is None:
        args.model = "mckt" if args.dataset in ("XES3G5M", "Junyi", "POJ") else "mkt"
    if args.model == "mkt" and args.content is not None:
        parser.error("Exercise text is only used by --model mckt")
    if args.model == "mckt" and args.content is None:
        args.content = args.train.with_name("qid2content_emb.json")
    if args.checkpoint is not None and args.checkpoint.exists():
        parser.error(f"Refusing to overwrite {args.checkpoint}")
    return args


def run(args):
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, validation, test, beta = getDataLoader(
        args.batch_size, args.num_questions, args.max_step,
        train_path=args.train, test_path=args.test, id_base=args.id_base,
        train_ids_path=args.train_ids, test_ids_path=args.test_ids, seed=args.split_seed,
    )
    config = dict(
        emb_dim=C.EMB_DIM, input_size=C.EMB_DIM, num_layers=args.layers,
        dropout_prob=C.DROP_PRO, d_state=C.d_state, d_conv=C.d_conv, expand=C.expand,
        backend="cuda" if device.type == "cuda" else "torch",
    )
    if args.model == "mckt":
        used = torch.zeros(args.num_questions + 1, dtype=torch.bool)
        for loader in (train, validation, test):
            used[loader.dataset[..., 0]] = True
        used[0] = False
        content = load_content(args.content, args.num_questions, args.id_base,
                               required_ids=used.nonzero(as_tuple=True)[0])
        model = MambaCont(**config, difficulty=beta, ques_cont=content)
    else:
        model = BiMamba4KT(**config, difficulty=beta)

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR)
    print(f"{args.model.upper()} dataset={args.dataset} device={device} "
          f"seed={args.seed} split_seed={args.split_seed} id_base={args.id_base}")
    best_epoch = fit(model, train, validation, optimizer, device, args.epochs, args.patience)
    if args.checkpoint is not None:
        with args.checkpoint.open("xb") as stream:
            torch.save({
                "state_dict": model.state_dict(), "model": args.model, "config": config,
                "dataset": args.dataset, "id_base": args.id_base, "best_epoch": best_epoch,
                "seed": args.seed, "split_seed": args.split_seed,
            }, stream)
    metrics = evaluate(model, test, device)
    print(f"Restored epoch {best_epoch}  test_loss={metrics['loss']:.6f} "
          f"test_auc={metrics['auc']:.4f} test_acc={metrics['acc']:.4f} n={metrics['count']}")
    return metrics


if __name__ == "__main__":
    run(parse_args())
