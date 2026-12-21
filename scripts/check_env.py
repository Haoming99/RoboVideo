"""Check that this machine can run the pilots. Prints one line per check and exits non-zero on failure.

    python scripts/check_env.py            # what the dataset build needs
    python scripts/check_env.py --all      # also the detection-baseline packages and models
    python scripts/check_env.py --no-hf    # skip Hugging Face model access checks
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys

OK, FAIL, WARN = "[ ok ]", "[FAIL]", "[warn]"
failures = 0


def report(status: str, msg: str) -> None:
    global failures
    failures += status == FAIL
    print(f"{status} {msg}")


def check_python() -> None:
    v = sys.version_info
    report(OK if v >= (3, 10) else FAIL, f"python {v.major}.{v.minor}")


def check_packages(full: bool) -> None:
    mods = [("numpy", ""), ("imageio", ""), ("imageio_ffmpeg", ""), ("tensorflow", "data"),
            ("tensorflow_datasets", "data"), ("torch", "gen"), ("diffusers", "gen"), ("transformers", "gen"),
            ("cosmos_guardrail", "gen")]
    if full:
        mods.append(("sklearn", "detect"))
    for mod, extra in mods:
        try:
            m = importlib.import_module(mod)
            report(OK, f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            report(FAIL, f"{mod} missing ({e.__class__.__name__}); pip install -e '.[{extra or 'data,gen,detect'}]'")


def check_diffusers() -> None:
    try:
        import diffusers
        missing = [n for n in ("Cosmos3OmniPipeline", "WanImageToVideoPipeline") if not hasattr(diffusers, n)]
        report(FAIL if missing else OK, f"diffusers pipelines {'missing ' + str(missing) if missing else 'Cosmos 3 + Wan2.2'}"
               + ("; pip install -U 'diffusers>=0.43'" if missing else ""))
    except Exception as e:  # noqa: BLE001
        report(FAIL, f"diffusers: {e}")


def check_gpu() -> None:
    try:
        import torch
        n = torch.cuda.device_count()
        names = ", ".join(torch.cuda.get_device_name(i) for i in range(n))
        report(OK if n else FAIL, f"CUDA GPUs: {n} {names}")
    except Exception as e:  # noqa: BLE001
        report(FAIL, f"torch CUDA check failed: {e}")


def check_ffmpeg() -> None:
    try:
        import imageio_ffmpeg
        report(OK, f"ffmpeg {imageio_ffmpeg.get_ffmpeg_exe()}")
    except Exception as e:  # noqa: BLE001
        report(FAIL if not shutil.which("ffmpeg") else WARN, f"imageio-ffmpeg: {e}")


def check_gcs() -> None:
    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        ok = tf.io.gfile.exists("gs://gresearch/robotics/droid/1.0.1/dataset_info.json")
        report(OK if ok else FAIL, "read gs://gresearch/robotics (DROID / Bridge)")
    except Exception as e:  # noqa: BLE001
        report(FAIL, f"GCS access failed: {e}  (see docs/dataset_build.md, 'Troubleshooting')")


def check_hf(full: bool) -> None:
    repos = ["nvidia/Cosmos3-Nano", "nvidia/Cosmos-1.0-Guardrail", "Wan-AI/Wan2.2-I2V-A14B-Diffusers"]
    if full:
        repos += ["facebook/dinov2-base", "MCG-NJU/videomae-base-finetuned-kinetics", "facebook/vjepa2-vitl-fpc64-256"]
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for repo in repos:
            try:
                api.model_info(repo, files_metadata=False)
                api.auth_check(repo)
                report(OK, f"huggingface {repo}")
            except Exception as e:  # noqa: BLE001
                report(FAIL, f"huggingface {repo}: {e.__class__.__name__}. Run `huggingface-cli login` and accept the "
                             f"license on https://huggingface.co/{repo} if it asks")
    except Exception as e:  # noqa: BLE001
        report(FAIL, f"huggingface_hub: {e}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-hf", action="store_true")
    p.add_argument("--no-gcs", action="store_true")
    p.add_argument("--all", action="store_true", help="also check detection-baseline packages and models")
    a = p.parse_args()
    check_python()
    check_packages(a.all)
    check_diffusers()
    check_gpu()
    check_ffmpeg()
    if not a.no_gcs:
        check_gcs()
    if not a.no_hf:
        check_hf(a.all)
    print("\nall checks passed" if not failures else f"\n{failures} check(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
