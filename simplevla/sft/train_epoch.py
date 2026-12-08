"""Run one epoch with the full-run scheduler and save a resumable checkpoint."""

import argparse
import json
import math
from pathlib import Path

from simplevla.eval.contract import ROOT, write_json
from simplevla.sft.data import Collator, load_training_rows


def stop_after_epoch(callback_class, epoch):
    class StopAfterEpoch(callback_class):
        checkpoint = None

        def on_epoch_end(self, arguments, state, control, **kwargs):
            if not math.isclose(state.epoch or 0.0, epoch, abs_tol=1e-6):
                raise RuntimeError(f"expected epoch {epoch} boundary, got {state.epoch}")
            control.should_save = True
            control.should_training_stop = True
            self.checkpoint = Path(arguments.output_dir) / f"checkpoint-{state.global_step}"
            return control

    return StopAfterEpoch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    run = json.loads(args.settings.read_text())
    from transformers import (
        AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments,
    )
    import torch

    settings = run["optimizer"]
    ckpt_dir = Path(run.get("checkpoint_dir", Path(run["out"]) / "checkpoints"))
    training = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=run["epochs"],
        per_device_train_batch_size=settings["per_device_train_batch_size"],
        gradient_accumulation_steps=settings["gradient_accumulation_steps"],
        learning_rate=settings["learning_rate"],
        warmup_steps=settings["warmup_ratio"],
        lr_scheduler_type=settings["lr_scheduler_type"],
        weight_decay=settings["weight_decay"],
        optim="adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=run.get("deepspeed_config") or str(
            ROOT / "VLN/LLaMA-Factory/examples/deepspeed/ds_z3_config.json"),
        save_strategy="epoch",
        save_only_model=False,
        remove_unused_columns=False,
        report_to=[],
        logging_steps=settings["logging_steps"],
        seed=settings["seed"],
        data_seed=settings["seed"],
        ddp_find_unused_parameters=False,
    )
    rows = load_training_rows(Path(run["data"]), Path(run["validation"]))
    processor = AutoProcessor.from_pretrained(run["base_model"], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        run["base_model"], dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Qwen3.5-4B must have all parameters trainable")
    callback = stop_after_epoch(TrainerCallback, args.epoch)
    trainer = Trainer(
        model=model, args=training, train_dataset=rows,
        data_collator=Collator(processor, settings["cutoff_len"]),
        processing_class=processor, callbacks=[callback],
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if trainer.is_world_process_zero():
        checkpoint = callback.checkpoint
        if not checkpoint or not (checkpoint / "trainer_state.json").is_file():
            raise RuntimeError("epoch checkpoint was not saved")
        if not list(checkpoint.glob("model*.safetensors")):
            raise RuntimeError(f"checkpoint has no standalone model weights: {checkpoint}")
        write_json(Path(run["out"]) / f"epoch-{args.epoch:03d}.json", {
            "epoch": args.epoch, "step": trainer.state.global_step,
            "checkpoint": str(checkpoint.resolve()),
        })


if __name__ == "__main__":
    main()
