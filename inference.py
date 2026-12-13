# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = []
# ///
"""Run with `python inference.py` after installing the project environment."""

import argparse
import sys
import time
from pathlib import Path

import torch

from refvsr_inference.checkpoints import load_checkpoints
from refvsr_inference.media import VideoWriter, input_fps, input_frame_count, iter_frames
from refvsr_inference.models.wan.sampling import WanVSRPipeline
from refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame


def _format_duration(seconds):
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _progress_line(processed, total, elapsed):
    rate = processed / elapsed if elapsed > 0 else 0.0
    if total:
        remaining = max(total - processed, 0)
        percent = 100.0 * processed / total
        eta = remaining / rate if rate > 0 else 0.0
        return (
            f"Frames {processed}/{total} ({percent:5.1f}%) | "
            f"{remaining} left | {rate:.2f} fps | ETA {_format_duration(eta)}"
        )
    return f"Frames {processed} | {rate:.2f} fps | elapsed {_format_duration(elapsed)}"


class _Progress:
    def __init__(self, total, started):
        self.total = total
        self.started = started
        self.tty = sys.stdout.isatty()
        self.interval = max(1, (total or 100) // 20)
        self.last_time = 0.0
        self.last_processed = -1

    def update(self, processed, *, force=False):
        now = time.perf_counter()
        if not force:
            if self.tty and now - self.last_time < 0.1:
                return
            if not self.tty and processed % self.interval:
                return
        self.last_time = now
        self.last_processed = processed
        line = _progress_line(processed, self.total, now - self.started)
        if self.tty:
            print(f"\r{line}", end="", flush=True)
        else:
            print(line, flush=True)

    def finish(self, processed):
        if processed != self.last_processed:
            self.update(processed, force=True)
        if self.tty:
            print()


def parse_args():
    parser = argparse.ArgumentParser(description="RelayVSR 4x video super-resolution")
    project_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--input", type=Path, default=project_root / "assets" / "demo" / "input.mp4",
        help="Video or ordered frame directory (default: assets/demo/input.mp4)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output MP4")
    weights = project_root / "weights"
    parser.add_argument(
        "--wan-checkpoint", type=Path, default=weights / "wan.safetensors",
        help="Wan checkpoint (default: weights/wan.safetensors)",
    )
    parser.add_argument(
        "--flash-checkpoint", type=Path, default=weights / "flash.safetensors",
        help="Flash checkpoint (default: weights/flash.safetensors, S step-60000 EMA)",
    )
    parser.add_argument("--window-size", type=int, default=16, help="Reference interval + 1")
    parser.add_argument(
        "--wan-context-frames",
        type=int,
        help="Wan temporal KV-cache/attention window; lower it for high resolution or low VRAM",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Flash residual strength in [0, 1]; 0 is bicubic, 1 is the full model",
    )
    parser.add_argument("--fps", help="Override FPS; required for frame directories")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def main(args):
    if args.window_size < 2 or args.cpu_threads < 1:
        raise ValueError("Require window-size >= 2 and cpu-threads >= 1.")
    if not 0.0 <= args.strength <= 1.0:
        raise ValueError("Require 0 <= strength <= 1.")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Output must end with .mp4.")
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Input and output must differ.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}; use --overwrite to replace it.")
    for checkpoint in (args.wan_checkpoint, args.flash_checkpoint):
        if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
            raise FileNotFoundError(f"RelayVSR checkpoint not found: {checkpoint}")
    torch.set_num_threads(args.cpu_threads)
    fps = input_fps(args.input, args.fps)
    total_frames = input_frame_count(
        args.input, start_frame=args.start_frame, max_frames=args.max_frames
    )
    device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    wan, flash = load_checkpoints(
        args.wan_checkpoint,
        args.flash_checkpoint,
        device=device,
        dtype=dtype,
        residual_scale=args.strength,
    )
    if args.wan_context_frames is not None:
        if args.wan_context_frames < 1:
            raise ValueError("Require --wan-context-frames >= 1.")
        wan.config.temporal_context_frames = args.wan_context_frames
    sampler = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": args.seed,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    sampler.prepare_streaming(
        model=wan, prompt_embeds=wan.prompt_embeds, device=device, compute_dtype=dtype
    )
    stream = CollaborativeFrameStream(
        wan_model=wan,
        flash_model=flash,
        wan_pipeline=sampler,
        prompt_embeds=wan.prompt_embeds,
        device=device,
        compute_dtype=dtype,
        window_size=args.window_size,
        seed=args.seed,
    )
    frames = iter_frames(args.input, max_frames=args.max_frames, start_frame=args.start_frame)
    packets = (InputFrame(i, rgb, source_time=i / float(fps)) for i, rgb in enumerate(frames))
    started = time.perf_counter()
    progress = _Progress(total_frames, started)
    if total_frames is None:
        print(f"Processing frames from {args.input}...", flush=True)
    else:
        print(f"Processing {total_frames} frames from {args.input}...", flush=True)
    processed = 0
    try:
        with VideoWriter(args.output, fps) as writer:
            for result in stream.frames(packets):
                rgb = result.rgb[0].add(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
                writer.write(rgb.permute(1, 2, 0).contiguous().cpu())
                processed += 1
                progress.update(processed)
    finally:
        packets.close()
        frames.close()
        progress.finish(processed)
    print(f"Saved {writer.frames} frames to {args.output} ({time.perf_counter() - started:.2f}s)")


if __name__ == "__main__":
    main(parse_args())
