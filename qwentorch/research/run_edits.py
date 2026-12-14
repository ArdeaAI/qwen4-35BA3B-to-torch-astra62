"""Run the CPU pilot from the checkout with python -m qwentorch.research.run_edits."""

import argparse
import gzip
import hashlib
import json
import math
import platform
import random
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import Qwen4LanguageModel
from qwentorch.model.delta_net import GatedDeltaNet
from qwentorch.research.bindings import Episode, episode
from qwentorch.research.edit_trial import ARMS, Arm, evaluate, training_loss


@dataclass(frozen=True)
class Settings:
    steps: int = 512
    batch_size: int = 16
    test_episodes: int = 256
    seeds: tuple[int, ...] = (17, 31, 53)
    test_seed: int = 7117
    lr: float = 0.003
    threads: int = 4
    memory_half_lives: tuple[int, ...] = (1, 3, 8, 24)


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(settings: Settings, seed: int, path: Path) -> list[tuple[list[Episode], list[int]]]:
    rng = random.Random(seed)
    schedule = []
    with gzip.open(path, "xt", encoding="utf-8") as handle:
        for _ in range(settings.steps):
            batch = [episode(rng, test=False) for _ in range(settings.batch_size)]
            roles = rng.choices((0, 1, 2, 3), weights=(3, 1, 1, 1), k=len(batch))
            for e, role in zip(batch, roles, strict=True):
                handle.write(json.dumps({"episode": asdict(e), "query_role": role}) + "\n")
            schedule.append((batch, roles))
    return schedule


def _fit(settings: Settings, seed: int, arm: Arm, schedule: list[tuple[list[Episode], list[int]]], test: list[Episode], folder: Path) -> tuple[dict[str, float], list[float]]:
    torch.manual_seed(seed)
    model = Qwen4LanguageModel(TINY_CONFIG.text_config)
    if arm != "stock":
        # Give the bottleneck a gradient across an eight-token record from update one.
        # This sets the scalar decay at zero input. Delta writes also affect retention.
        with torch.no_grad():
            half_lives = torch.tensor(settings.memory_half_lives, dtype=torch.float32)
            for layer in model.modules():
                if isinstance(layer, GatedDeltaNet):
                    layer.A_log.copy_((math.log(2) / (half_lives * F.softplus(layer.dt_bias))).log())
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=0.01)
    start = time.perf_counter()
    with (folder / "training.jsonl").open("x", buffering=1) as log:
        for step, (examples, roles) in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, arm, examples, roles)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {arm=} {seed=} {step=}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps({"step": step, "loss": loss.item(), "preclip_grad_norm": grad.item()}) + "\n")
            if step % 128 == 0:
                print(f"Seed {seed} {arm} update {step}/{settings.steps} loss {loss.item():.3f}", flush=True)
    train_seconds = time.perf_counter() - start
    model.eval()
    start = time.perf_counter()
    rows = []
    for i in range(0, len(test), settings.batch_size):
        rows.extend(evaluate(model, test[i : i + settings.batch_size]))
    eval_seconds = time.perf_counter() - start
    if any(not math.isfinite(v) for row in rows for v in row.values()):
        raise FloatingPointError(f"Non-finite evaluation in {folder}")
    _json(folder / "episodes.json", rows)
    metrics = {key: mean(row[key] for row in rows) for key in rows[0]}
    for shared in (False, True):
        cohort = [row for row, e in zip(rows, test, strict=True) if e.shared_endpoint == shared]
        if cohort:
            metrics["shared_after" if shared else "shared_before"] = mean(row["both_assignments"] for row in cohort)
    metrics.update(
        train_seconds=train_seconds,
        eval_seconds=eval_seconds,
        parameters=sum(p.numel() for p in model.parameters()),
        parameters_with_final_gradient=sum(p.numel() for p in model.parameters() if p.grad is not None),
        optimizer_steps=len(schedule),
        # Stock scores four full prompts and reuses its fourth logit. Memory arms score four records and five one-token queries.
        training_input_tokens=len(schedule) * settings.batch_size * (36 if arm == "stock" else 37),
        weighted_answer_terms=len(schedule) * settings.batch_size * 5,
    )
    _json(folder / "metrics.json", metrics)
    torch.save(model.state_dict(), folder / "weights.pt")
    return metrics, [row["both_assignments"] for row in rows]


def _summary(settings: Settings, results: dict[int, dict[Arm, dict[str, float]]], gains: list[list[float]]) -> str:
    # The same held-out episodes are reused by all seeds. Resample whole episodes after pairing across seeds.
    by_episode = [mean(column) for column in zip(*gains, strict=True)]
    rng = random.Random(614)
    draws = sorted(mean(rng.choices(by_episode, k=len(by_episode))) for _ in range(2000))
    gain = mean(by_episode)
    readback_gain = mean(arms["transport"]["replay_both"] - arms["replay"]["replay_both"] for arms in results.values())
    lines = [
        "# Transferable memory edits",
        "",
        f"Transport training changed both-assignment exact accuracy by **{gain:+.1%}** relative to replay training.",
        f"The 95% paired episode bootstrap interval is [{draws[49]:+.1%}, {draws[1949]:+.1%}] conditional on these {len(results)} trained seed pairs.",
        f"The gain on re-encoded recipients was {readback_gain:+.1%}. Subtracting that gain gives an edit-specific contrast of {gain - readback_gain:+.1%}.",
        "",
        "Every both-assignment success requires eight correct full-vocabulary predictions. A replay reads the revised recipient.",
        "Intact reads the revised token prefix through the ordinary decoder. Before/after columns split the primary score by the shared donor endpoint.",
        "",
        "| Seed | Arm | Both | Both recipients | Shared before | Shared after | Single exact | Replay both | Intact both | Wrong address | Matrix error | Train seconds |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, arms in results.items():
        for arm in ARMS:
            m = arms[arm]
            lines.append(
                f"| {seed} | {arm} | {m['both_assignments']:.1%} | {m['both_recipients']:.1%} | {m['shared_before']:.1%} | {m['shared_after']:.1%} | {m['single_exact']:.1%} | "
                f"{m['replay_both']:.1%} | {m['intact_both']:.1%} | {m['wrong_address_exact']:.1%} | {m['relative_matrix_error']:.2f} | {m['train_seconds']:.1f} |"
            )
    matched = [arms["transport"] for arms in results.values()]
    reconstruction = min(mean(arms[a]["replay_both"] for arms in results.values()) for a in ("transport", "replay"))
    passes = (
        reconstruction >= 0.70
        and all(mean(m[key] for m in matched) >= 0.60 for key in ("shared_before", "shared_after"))
        and gain >= 0.10
        and gain - readback_gain >= 0.05
        and mean(m["both_recipients"] for m in matched) >= 0.40
        and all(mean(seed_gains) > 0 for seed_gains in gains)
    )
    if passes:
        verdict = "Meets the prespecified screen for a larger study."
    elif reconstruction < 0.70:
        verdict = "The memory readback competence check failed. This run cannot isolate edit composition."
    else:
        verdict = "Falls short of the prespecified screen. Compare single-edit, intact, replay and endpoint-split scores before interpreting the failure."
    lines.extend(["", verdict, "", f"Final update {settings.steps}. Per-episode outcomes, loss traces, timings and final weights are in each seed/arm directory."])
    return "\n".join(lines) + "\n"


def run(settings: Settings, root: Path) -> Path:
    if min(settings.steps, settings.batch_size, settings.threads) < 1 or settings.test_episodes < 2 or not settings.seeds or len(set(settings.seeds)) != len(settings.seeds):
        raise ValueError("Expected positive budgets, at least two evaluation episodes and distinct initialization seeds")
    torch.set_num_threads(settings.threads)
    torch.use_deterministic_algorithms(True)
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="memory-edits-", dir=root))
    print(f"Writing CPU experiment to {out}", flush=True)
    repo = Path(__file__).resolve().parents[2]
    sources = sorted((repo / "qwentorch" / "research").glob("*.py")) + sorted((repo / "qwentorch" / "model").glob("*.py")) + [repo / "uv.lock"]
    _json(
        out / "settings.json",
        {
            "settings": asdict(settings),
            "model": asdict(TINY_CONFIG.text_config),
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": "cpu",
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "source_sha256": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        },
    )
    rng = random.Random(settings.test_seed)
    test = [replace(episode(rng, test=True), shared_endpoint=bool(i % 2)) for i in range(settings.test_episodes)]
    _json(out / "heldout.json", [asdict(e) for e in test])
    results: dict[int, dict[Arm, dict[str, float]]] = {}
    gains = []
    for index, seed in enumerate(settings.seeds):
        schedule = prepare(settings, seed, out / f"train-{seed}.jsonl.gz")
        results[seed] = {}
        primary = {}
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            folder = out / str(seed) / arm
            folder.mkdir(parents=True)
            results[seed][arm], primary[arm] = _fit(settings, seed, arm, schedule, test, folder)
        gains.append([t - r for t, r in zip(primary["transport"], primary["replay"], strict=True)])
    (out / "SUMMARY.md").write_text(_summary(settings, results, gains), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(run(Settings(), args.output) / "SUMMARY.md", flush=True)


if __name__ == "__main__":
    main()
