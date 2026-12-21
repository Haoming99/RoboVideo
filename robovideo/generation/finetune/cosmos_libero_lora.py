# Cosmos-Predict2.5-2B LoRA post-training on LIBERO videos.
#
# This file is meant to be copied into a checkout of
# https://github.com/nvidia-cosmos/cosmos-predict2.5 at
#   cosmos_predict2/experiments/base/libero_lora.py
# (scripts/policy/finetune_cosmos.sh does that). That package is auto-imported, which
# registers the experiment below with Hydra. It mirrors the official
# `predict2_lora_training_2b_cosmos_nemo_assets_txt` recipe, with LIBERO data and
# Image2World-heavy conditioning, because we generate from a single first frame.
#
# Settings read from the environment so the same file serves several runs:
#   LIBERO_COSMOS_DATA   folder with videos/*.mp4 and metas/*.txt  (export_libero --cosmos_dir)
#   LIBERO_COSMOS_H/W    training resolution, default 480 x 480 (LIBERO is square, 128 px native)
#   LIBERO_COSMOS_ITERS  max iterations, default 6000
#   LIBERO_COSMOS_NAME   job name, default 2b_libero_lora

import os

from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_video import (
    VideoDataset,
    get_generic_dataloader,
    get_sampler,
)
from cosmos_predict2.config import MODEL_CHECKPOINTS, ModelKey

DEFAULT_CHECKPOINT = MODEL_CHECKPOINTS[ModelKey(post_trained=False)]

_H = int(os.environ.get("LIBERO_COSMOS_H", 480))
_W = int(os.environ.get("LIBERO_COSMOS_W", 480))
_ITERS = int(os.environ.get("LIBERO_COSMOS_ITERS", 6000))
_NAME = os.environ.get("LIBERO_COSMOS_NAME", "2b_libero_lora")

libero_dataset = L(VideoDataset)(
    dataset_dir=os.environ.get("LIBERO_COSMOS_DATA", "datasets/libero_cosmos/train"),
    num_frames=93,
    video_size=(_H, _W),
)

libero_dataloader = L(get_generic_dataloader)(
    dataset=libero_dataset,
    sampler=L(get_sampler)(dataset=libero_dataset),
    batch_size=1,
    drop_last=True,
    num_workers=6,
    pin_memory=True,
)

_callbacks = {
    k: dict(save_s3=False)
    for k in [
        "heart_beat", "device_monitor", "every_n_sample_reg", "every_n_sample_ema",
        "wandb", "wandb_10x", "dataloader_speed",
    ]
}
_callbacks["iter_speed"] = dict(hit_thres=200, save_s3=False)
_callbacks["every_n_sample_reg"]["every_n"] = 1000
_callbacks["every_n_sample_ema"]["every_n"] = 1000

predict2_lora_training_2b_libero = dict(
    defaults=[
        f"/experiment/{DEFAULT_CHECKPOINT.experiment}",
        {"override /data_train": "mock"},
        {"override /data_val": "mock"},
        "_self_",
    ],
    job=dict(project="cosmos_predict_v2p5", group="lora", name=_NAME),
    dataloader_train=libero_dataloader,
    checkpoint=dict(
        load_path=DEFAULT_CHECKPOINT.s3.uri,
        load_from_object_store=dict(enabled=False),
        save_to_object_store=dict(enabled=False),
        save_iter=1000,
    ),
    optimizer=dict(lr=2 ** (-14.5), weight_decay=0.001),
    scheduler=dict(f_max=[0.5], f_min=[0.2], warm_up_steps=[500], cycle_lengths=[100000]),
    trainer=dict(run_validation=False, logging_iter=50, max_iter=_ITERS, callbacks=_callbacks),
    model=dict(
        config=dict(
            use_lora=True,
            lora_rank=32,
            lora_alpha=32,
            lora_target_modules="q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2",
            init_lora_weights=True,
            # We generate from one first frame, so train mostly Image2World, with some
            # Video2World so longer clips can be extended autoregressively.
            min_num_conditional_frames=1,
            max_num_conditional_frames=2,
            conditional_frames_probs={1: 0.7, 2: 0.3},
            conditional_frame_timestep=-1.0,
            conditioning_strategy="frame_replace",
            denoise_replace_gt_frames=True,
        ),
    ),
    model_parallel=dict(context_parallel_size=1),
)

ConfigStore.instance().store(
    group="experiment", package="_global_", name="predict2_lora_training_2b_libero",
    node=predict2_lora_training_2b_libero,
)
