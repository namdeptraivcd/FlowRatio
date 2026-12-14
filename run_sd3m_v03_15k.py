"""Train FlowRatio v0.3 on the saved 15K pairs and extend the fixed OPDv1 evaluation."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock, Timeout

from eval_sd3m_v04 import N_EVAL, NAMES, PROTOCOL, SCORERS, eval_command, freeze_prompts
from pv01.artifacts import read_json
from run_sd3m_v04 import published_checkpoint, run_train


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="completed 15K PNAPO/v0.4 run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "train", "eval"), required=True)
    parser.add_argument("--max-epochs", type=int, help="use full passes instead of the original 600-step budget")
    parser.add_argument("--previous-v03", type=Path, help="reuse an earlier v0.3 evaluation as an additional comparator")
    args = parser.parse_args()
    args.source, args.out = args.source.resolve(), args.out.resolve()
    if args.source.is_relative_to(args.out) or args.out.is_relative_to(args.source):
        parser.error("--out must be independent of the completed --source run")
    if args.max_epochs is not None and args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    if args.previous_v03 is not None:
        args.previous_v03 = args.previous_v03.resolve()
        if args.max_epochs is None:
            parser.error("--previous-v03 requires an epoch budget for the new arm")
        if args.previous_v03.is_relative_to(args.out) or args.out.is_relative_to(args.previous_v03):
            parser.error("--out must be independent of --previous-v03")
    if any(ch in str(args.source) + str(args.out) for ch in ",[*?"):
        parser.error("run paths must be usable as literal input paths")
    return args


def evaluate(args):
    import eval as evaluator
    from pv01.eval_reuse import reuse_images

    earlier = args.source / "eval"
    source = earlier / PROTOCOL
    manifest = read_json(earlier / "prompt_selection.json")
    content = (earlier / f"opdv1_{N_EVAL}.txt").read_bytes()
    if (manifest["n_prompts"] != N_EVAL or len(content.splitlines()) != N_EVAL
            or sha256(content).hexdigest() != manifest["selected_sha256"]):
        raise ValueError("The saved OPDv1 list does not match its 2,000-prompt manifest")
    protocol = read_json(source / "v04_evaluation.json")
    expected = dict(resolution=512, cfg=7.0, steps=50, precision="bf16", t5_tokens=128, seed=[0],
                    num_shards=1, render_batch=2, score_batch=8, scorers=list(SCORERS),
                    selected_sha256=manifest["selected_sha256"])
    if protocol != expected or read_json(source / "summary.json")["n_images_per_method"] != N_EVAL:
        raise ValueError("Expected the completed CFG 7 comparison on the frozen OPDv1 prompts")

    config = SimpleNamespace(out=args.out / "eval", count=N_EVAL, dry_run=False, stage="all", shard=0,
                             num_shards=1, batch=protocol["render_batch"], score_batch=protocol["score_batch"],
                             pnapo=published_checkpoint(SimpleNamespace(out=args.source), "pnapo"),
                             flowratio_v04=published_checkpoint(SimpleNamespace(out=args.source), "flowratio_v04"))
    config.out.mkdir(parents=True, exist_ok=True)
    with FileLock(config.out / ".compare.lock", timeout=0):
        prompts = freeze_prompts(config, content, manifest)
        extra = {}
        cache_names = NAMES
        if args.previous_v03 is not None:
            prev = args.previous_v03
            checkpoint = published_checkpoint(SimpleNamespace(out=prev), "flowratio_v03")
            receipt = read_json(prev / "train" / "flowratio_v03" / "complete.json")
            dataset_sha = sha256((args.source / "dataset-complete.json").read_bytes()).hexdigest()
            if receipt["inputs"]["dataset_sha256"] != dataset_sha:
                raise ValueError("The previous v0.3 checkpoint used a different training dataset")
            extra["flowratio_v03"] = checkpoint
            cache_names = (*NAMES, "flowratio_v03")
            source = prev / "eval" / PROTOCOL
        reference = "flowratio_v04"
        if args.stage == "eval":
            reference = "flowratio_v03" if args.max_epochs is None else f"flowratio_v03_{args.max_epochs}ep"
            extra[reference] = published_checkpoint(args, "flowratio_v03")
        command = eval_command(config, prompts, (*NAMES, *extra), extra_checkpoints=extra, reference=reference)
        render = evaluator.parse(command)
        cached = reuse_images(render, source, cache_names, require_scores=True)
        print(f"Reused the verified 2,000 images and scores per model: {cached}", flush=True)
        if args.stage == "eval":
            evaluator.generate_and_score(render)
            evaluator.summarize(render)
            print(f"Summary: {Path(evaluator.proto_dir(render)) / 'summary.md'}", flush=True)


def main():
    args = parse()
    if args.stage == "train":
        args.pair_count, args.train_steps, args.pairs_per_update, args.dry_run = 15_000, 600, 32, False
        run_train(args, "flowratio_v03", data_source=args.source, max_epochs=args.max_epochs)
    else:
        evaluate(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, Timeout) as exc:
        raise SystemExit(str(exc)) from exc
