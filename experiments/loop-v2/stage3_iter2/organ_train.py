"""Matched S0, S2a and bridge-free E2 training and native-grid organ evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
from iter2_runtime import bootstrap, file_sha, io_slot, utc

bootstrap()

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from organ_data import BATCH, BASE, OUT, SEED, STUDIES, UPDATES, WIDTH, load_stream, read_patches, write_json
from organ_eval import evaluate
from organ_gate import fit_gate
from organ_loss import positive_dice_stats, positive_weight, region_targets, segmentation_loss

ENCODER_PEAK_LR = 2.5e-4
DECODER_PEAK_LR = 1.25e-3
DECODER_INIT_BIAS = -1.5
WARMUP = 40
HEAD_STEPS = 100
PROTOCOL = "organ-v4-lpft-5xheadlr-neg1p5bias"


def reset_decoder(head):
    from dynamic_network_architectures.building_blocks.patch_encode_decode import LayerNormNd

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(SEED)
        for module in head.modules():
            if isinstance(module, LayerNormNd):
                module.weight.fill_(1)
                module.bias.zero_()
            elif hasattr(module, "reset_parameters"):
                module.reset_parameters()
            elif any(True for _ in module.parameters(recurse=False)):
                raise RuntimeError(f"Unknown decoder initializer for {type(module).__name__}")
        final = head.decode[-1]
        if not isinstance(final, nn.ConvTranspose3d) or final.out_channels != 3 or final.bias is None:
            raise ValueError("Expected the native three-channel PatchDecode")
        final.bias.fill_(DECODER_INIT_BIAS)
    digest = hashlib.sha256()
    for value in head.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    sha = digest.hexdigest()
    # All tasks and arms keep the same native head, and supervise its first one or two channels.
    receipt = OUT / "organ_decoder_init_neg1p5_bias.json"
    initialization = dict(decoder_init_sha256=sha, seed=SEED, final_bias=DECODER_INIT_BIAS)
    with (OUT / "locks/organ_decoder.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            if json.loads(receipt.read_text()) != initialization:
                raise RuntimeError("Seed-17 decoder digest differs between matched arms")
        else:
            write_json(receipt, initialization)
    return sha


def model_for(arm):
    import e1_models
    from train_iter2 import initial_student

    if arm == "S0":
        path = BASE.parent / "weights/model.safetensors"
        net = e1_models.build("S0", "cpu", initialization=False)
        source = {"source": str(path), "sha256": file_sha(path)}
    else:
        net, source = initial_student("E2_V2" if arm == "E2" else "S2a", "cpu")
    sha = reset_decoder(net.up_projection)
    net = net.to("cuda").requires_grad_(True)
    if arm == "E2":
        net.gate.requires_grad_(False)
    if not any(p.requires_grad for p in net.parameters()):
        raise RuntimeError(f"{arm} has no trainable organ model parameters")
    return net, source, sha


def guarded_batch(study, rows):
    with io_slot():
        images, labels = read_patches(study, rows)
    return torch.from_numpy(images), torch.from_numpy(labels)


def batches(study, rows, begin, end):
    """Exactly one read-only lookahead, bounded at the fail-fast gate."""
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(guarded_batch, study, rows[(begin - 1) * BATCH:begin * BATCH])
        for step in range(begin, end + 1):
            images, labels = pending.result()
            if step < end:
                pending = reader.submit(guarded_batch, study, rows[step * BATCH:(step + 1) * BATCH])
            yield step, images, labels


def organ_param_groups(net):
    decoder = [p for p in net.up_projection.parameters() if p.requires_grad]
    excluded = {id(p) for p in decoder}
    if hasattr(net, "gate"):
        excluded.update(id(p) for p in net.gate.parameters())
    encoder = [p for p in net.parameters() if p.requires_grad and id(p) not in excluded]
    return decoder, encoder


def organ_lrs(step):
    curve = (step / WARMUP if step <= WARMUP else
             ((UPDATES - step + 1) / (UPDATES - WARMUP + 1)) ** .9)
    encoder_ramp = min(1., max(0., (step - HEAD_STEPS) / WARMUP))
    return DECODER_PEAK_LR * curve, ENCODER_PEAK_LR * curve * encoder_ramp


def organ_head_forward(net, arm, channels, ct):
    if arm == "E2":
        with torch.no_grad():
            states, rope, grid = net.cycle_states(ct)
            tokens = tuple(net.exit_tokens(h, rope) for h in reversed(states))
        return tuple(net.decode(x, grid)[:, :channels] for x in tokens)
    with torch.no_grad():
        states, grid = net._encoded(ct)
        x = states[-1]
        spatial = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *grid)
    return (net.up_projection(spatial)[:, :channels],)


def organ_forward(net, arm, channels):
    if arm == "E2":
        def forward(ct):
            (h6, h10, h14), rope, grid = net.cycle_states(ct)
            deep = net.decode(net.exit_tokens(h14, rope), grid)[:, :channels]
            medium = net.decode(net.exit_tokens(h10, rope), grid)[:, :channels]
            shallow = net.decode(net.exit_tokens(h6, rope), grid)[:, :channels]
            return deep, medium, shallow
    else:
        def forward(ct):
            return (net(ct)[:, :channels],)
    return forward


def organ_objective(predictions, truth, pos_weight=1.0):
    main = segmentation_loss(predictions[0], truth, pos_weight)
    if len(predictions) == 1:
        zero = main.new_zeros(())
        return main, main.detach(), zero, zero
    seg12, seg8 = (segmentation_loss(pred, truth, pos_weight) for pred in predictions[1:])
    return (main + .25 * seg12 + .20 * seg8) / 1.45, main.detach(), seg12.detach(), seg8.detach()


@torch.inference_mode(False)
@torch.enable_grad()
def train(net, study, arm, rows, report, progress):
    net.train()
    if arm == "E2":
        net.gate.eval().requires_grad_(False)
        if net.shared_core_grad_divisor != 1 or any(getattr(p, "_backward_hooks", None) for p in net.core.parameters()):
            raise RuntimeError("Unexpected gradient rescaling in E2 organ training")
    decoder, encoder = organ_param_groups(net)
    params = decoder + encoder
    decoder_bias = net.up_projection.decode[-1].bias
    frozen = {id(p) for p in net.gate.parameters()} if arm == "E2" else set()
    if (not torch.is_grad_enabled() or not decoder or not encoder or not decoder_bias.requires_grad
            or any(p.requires_grad != (id(p) not in frozen) for p in net.parameters())
            or any(p.is_inference() for p in params)):
        raise RuntimeError("Organ training needs autograd and trainable, non-inference parameters")
    optimizer = torch.optim.AdamW([dict(params=decoder, name="decoder", lr=0.), dict(params=encoder, name="encoder", lr=0.)],
                                  lr=0., betas=(.9, .98), weight_decay=.05, fused=True)
    stem = net.down_projection if arm == "E2" else net.net.down_projection
    encoder_probe = next(p for p in stem.parameters() if p.ndim >= 2 and p.requires_grad)
    initial_encoder = encoder_probe.detach().clone()
    channels = len(study.regions)
    full_forward = None
    totals = torch.zeros(6, device="cuda", dtype=torch.float64)
    gate_sum = torch.zeros((), device="cuda", dtype=torch.float64)
    gate_count = torch.zeros((), device="cuda", dtype=torch.long)
    for first, last in ((1, HEAD_STEPS), (HEAD_STEPS + 1, UPDATES)):
        for step, images, labels in batches(study, rows, first, last):
            ct, y = images.to("cuda", dtype=torch.bfloat16), labels.to("cuda")
            lr, encoder_lr = organ_lrs(step)
            pos_weight = positive_weight(step)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = encoder_lr
            optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(SEED + step)
            if step == HEAD_STEPS + 1:
                full_forward = torch.compile(organ_forward(net, arm, channels), dynamic=False, mode="default")
            if full_forward is not None:
                torch.compiler.cudagraph_mark_step_begin()
            with (io_slot() if step == HEAD_STEPS + 1 else nullcontext()), sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.enable_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions = organ_head_forward(net, arm, channels, ct) if full_forward is None else full_forward(ct)
                    truth = region_targets(y, channels)
                    loss, main, seg12, seg8 = organ_objective(predictions, truth, pos_weight)
                if step == 1:
                    if not all(pred.requires_grad for pred in predictions) or loss.grad_fn is None:
                        raise RuntimeError("Organ predictions or loss are detached before backward")
                    bias_before = decoder_bias.detach()[:channels].clone()
                loss.backward()
            if step == 1:
                if decoder_bias.grad is None:
                    raise RuntimeError("Backward did not reach the supervised decoder bias")
                bias_grad = decoder_bias.grad.detach()[:channels].abs().amax()
            norm = nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
            torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(norm),
                                "Non-finite organ loss or gradient")
            optimizer.step()
            report.update(step=step, pos_weight=pos_weight, lr_decoder=lr, lr_encoder=encoder_lr)
            if step in (1, HEAD_STEPS, HEAD_STEPS + 1, HEAD_STEPS + WARMUP):
                enc_grads = sum(p.grad is not None for p in encoder)
                enc_states = sum(p in optimizer.state for p in encoder)
                state = optimizer.state.get(encoder_probe, {})
                enc_adam_step = int(state["step"].item()) if state else 0
                delta = float((encoder_probe.detach() - initial_encoder).abs().amax())
                if step <= HEAD_STEPS and (enc_grads or enc_states or delta != 0.):
                    raise RuntimeError("Encoder changed during decoder-only warmup")
                if step > HEAD_STEPS and (enc_adam_step != step - HEAD_STEPS or not (0. < delta < float("inf"))):
                    raise RuntimeError("Encoder fine-tuning did not advance the patch projection")
                report["lpft_milestones"][str(step)] = dict(
                    step=step, lr_decoder=lr, lr_encoder=encoder_lr, encoder_grad_tensors=enc_grads,
                    encoder_adam_state_tensors=enc_states, encoder_optimizer_step=enc_adam_step,
                    encoder_patch_weight_delta_from_init=delta, decoder_optimizer_step=int(optimizer.state[decoder_bias]["step"].item()))
                if step in (HEAD_STEPS + 1, HEAD_STEPS + WARMUP):
                    report["completed_updates"] = step
                    progress()
            if step == 1:
                bias_delta = (decoder_bias.detach()[:channels] - bias_before).abs().amax()
                adam_step = int(optimizer.state[decoder_bias]["step"].item())
                if adam_step != 1 or not bool(torch.isfinite(bias_grad + bias_delta) & (bias_grad > 0) & (bias_delta > 0)):
                    raise RuntimeError("First organ optimizer step did not update the supervised decoder bias")
                report["first_update"] = dict(step=1, pos_weight=pos_weight, lr_decoder=lr, lr_encoder=encoder_lr,
                                              grad_enabled=torch.is_grad_enabled(),
                                              loss_grad_fn=type(loss.grad_fn).__name__, loss=float(loss.detach()),
                                              preclip_grad_norm=float(norm), decoder_bias_grad_absmax=float(bias_grad),
                                              decoder_bias_delta_absmax=float(bias_delta), optimizer="AdamW",
                                              optimizer_step=adam_step, trainable_tensors=len(params),
                                              frozen_gate_tensors=len(frozen), trainer_sha256=file_sha(__file__),
                                              pid=os.getpid())
                report["completed_updates"] = step
                progress()
                print("ORGAN_FIRST_UPDATE", json.dumps(report["first_update"]), flush=True)
            totals += torch.stack((loss.detach(), main, seg12, seg8, norm, (norm > 1).float())).double()
            if 201 <= step <= 250:
                with torch.no_grad():
                    hard_sum, count = positive_dice_stats(predictions[0].detach(), truth)
                    gate_sum += hard_sum.double()
                    gate_count += count
            if step % 25 == 0:
                values = (totals / 25).tolist()
                record = dict(step=step, pos_weight=pos_weight, lr=lr, lr_decoder=lr, lr_encoder=encoder_lr,
                              loss=values[0], primary_seg=values[1], seg_L12=values[2],
                              auxiliary_seg_L8=values[3], preclip_grad_norm=values[4], clip_fraction=values[5])
                report["intervals"].append(record)
                report["completed_updates"] = step
                totals.zero_()
                if step == 250:
                    n, s = int(gate_count), float(gate_sum)
                    running_pos_dice = s / n if n else 0.0
                    report["step_250"] = dict(first=201, last=250, pos_weight=pos_weight, positive_sample_regions=n, dice_sum=s,
                                              running_pos_dice=running_pos_dice, required_strictly_above=.15,
                                              passed=bool(running_pos_dice > .15))
                progress()
                print(study.dataset, arm, record, flush=True)
            del predictions, truth, loss, main, seg12, seg8, ct, y
    if arm == "E2" and any(p.grad is not None for p in net.gate.parameters()):
        raise RuntimeError("The frozen E2 gate received backbone-training gradients")
    net.zero_grad(set_to_none=True)


def save_model(path, net, report, calibration=None):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(model=net.state_dict(), protocol=PROTOCOL, task=report["task"], arm=report["arm"], seed=SEED,
                    steps=UPDATES, stream_sha256=report["stream_sha256"], decoder_init_sha256=report["decoder_init_sha256"],
                    source_sha256=report["initialization"]["sha256"], step_250=report["step_250"],
                    loss=report["loss"], schedule=report["schedule"], lpft_milestones=report["lpft_milestones"],
                    calibration=calibration), tmp)
    tmp.replace(path)
    return file_sha(path)


def restore_model(net, path, digest, report):
    if file_sha(path) != digest:
        raise RuntimeError(f"Checkpoint digest mismatch at {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    expected = dict(protocol=PROTOCOL, arm=report["arm"], task=report["task"], steps=UPDATES, seed=SEED,
                    source_sha256=report["initialization"]["sha256"], stream_sha256=report["stream_sha256"],
                    decoder_init_sha256=report["decoder_init_sha256"], loss=report["loss"], schedule=report["schedule"])
    if (any(saved.get(key) != value for key, value in expected.items())
            or not isinstance(saved.get("step_250", {}).get("passed"), bool)
            or (saved["step_250"]["first"], saved["step_250"]["last"]) != (201, 250)
            or set(saved.get("lpft_milestones", {})) != {"1", "100", "101", "140"}):
        raise ValueError(f"Incompatible organ checkpoint {path}")
    net.load_state_dict(saved["model"], strict=True)


def run(study, arm, directory, output):
    started = time.monotonic()
    with io_slot():
        prepared, rows = load_stream(study)
        if output.is_file():
            old = json.loads(output.read_text())
            if (old.get("protocol") == PROTOCOL and old.get("stream_sha256") == prepared["stream_sha256"]
                    and old["status"] == "complete"):
                return
        with torch.inference_mode(False), torch.enable_grad():
            net, source, sha = model_for(arm)
            grad_after_init = torch.is_grad_enabled()
    report = dict(status="training", protocol=PROTOCOL, started_utc=utc(), task=study.dataset, arm=arm, seed=SEED,
                  train_cases=prepared["train_cases"], val_cases=prepared["val_cases"], stream_sha256=prepared["stream_sha256"],
                  sample_count=len(rows), forced_label_counts=prepared["forcing_label_counts"], forced_foreground=4000,
                  batch=BATCH, updates=UPDATES, completed_updates=0, step=0, pos_weight=None, patch_size=WIDTH,
                  spacing_mm=list(study.spacing), hu_clip=[-1000, 1000], hu_divisor=1000, channels=list(study.regions),
                  initialization=source, decoder_init_sha256=sha, decoder_bias=DECODER_INIT_BIAS, decoder_init_seed=SEED,
                  n_parameters=sum(p.numel() for p in net.parameters()), mix_order_reduction=False,
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), gpu_name=torch.cuda.get_device_name(0),
                  shared_core_grad_divisor=1, gate_in_backbone_optimizer=False,
                  loss={"positive_sample_soft_dice": 1.0, "voxel_mean_bce": .5,
                        "pos_weight_schedule": {"initial": 20., "final": 1., "anneal_end_step": 200, "decay": "cosine"},
                        "gate_window_pos_weight": 1.0, "regions": "Dice over positive samples per region, BCE over all samples",
                        "exit_weights": {"L8": .20/1.45, "L12": .25/1.45, "L16": 1./1.45} if arm == "E2" else {"primary": 1.0}},
                  schedule=dict(decoder_peak_lr=DECODER_PEAK_LR, encoder_peak_lr=ENCODER_PEAK_LR, warmup=WARMUP,
                                encoder_frozen_steps=HEAD_STEPS, encoder_warmup=WARMUP,
                                poly=.9, clip_norm=1, optimizer="AdamW", parameter_groups=["decoder", "encoder"],
                                betas=[.9, .98], weight_decay=.05, precision="BF16 FlashAttention"),
                  grad_enabled_after_model_init=grad_after_init, lpft_milestones={}, intervals=[])

    def progress():
        with io_slot():
            write_json(directory / "train.progress.json", report)

    checkpoint = directory / ("backbone_final.pt" if arm == "E2" else "checkpoint_final.pt")
    train_receipt = directory / "backbone_train.json"
    final_path = directory / "checkpoint_final.pt"
    try:
        if train_receipt.exists():
            with io_slot():
                receipt = json.loads(train_receipt.read_text())
                restore_model(net, checkpoint, receipt["checkpoint_sha256"], report)
            report.update({k: receipt[k] for k in ("intervals", "completed_updates", "step", "pos_weight", "step_250",
                                                   "first_update", "lpft_milestones", "lr_decoder", "lr_encoder",
                                                   "train_wall_s", "peak_train_gpu_allocated_bytes")})
            report["backbone_checkpoint_sha256"] = receipt["checkpoint_sha256"]
        else:
            progress()
            torch.cuda.reset_peak_memory_stats()
            training_started = time.monotonic()
            train(net, study, arm, rows, report, progress)
            report.update(train_wall_s=time.monotonic() - training_started,
                          peak_train_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
            with io_slot():
                digest = save_model(checkpoint, net, report)
                write_json(train_receipt, {**report, "status": "complete", "checkpoint": str(checkpoint),
                                           "checkpoint_sha256": digest})
            report["backbone_checkpoint_sha256"] = digest
        gate = None
        if arm == "E2":
            report["status"] = "fitting_gate"
            progress()
            gate_path = directory / "gate_fit.json"
            with io_slot():
                prior = json.loads(gate_path.read_text()) if gate_path.exists() else {}
                if prior.get("status") == "complete" and "checkpoint_sha256" in prior:
                    restore_model(net, final_path, prior["checkpoint_sha256"], report)
                    gate = prior
            if gate is None:
                gate = fit_gate(net, study, report["train_cases"], report["val_cases"], directory)
                with io_slot():
                    gate["checkpoint_sha256"] = save_model(final_path, net, report, gate["calibration"])
                    write_json(gate_path, gate)
            report["gate_fit"] = gate
        report["status"] = "evaluating"
        progress()
        report["evaluation"] = evaluate(net, study, arm, report["val_cases"], directory,
                                        gate["calibration"] if gate else None)
        report["evaluation"].update(training_step=report["step"], training_pos_weight=report["pos_weight"])
        report.update(status="complete", finished_utc=utc(), wall_s=time.monotonic() - started,
                      checkpoint=str(final_path),
                      checkpoint_sha256=gate["checkpoint_sha256"] if gate else report["backbone_checkpoint_sha256"])
    except Exception as exc:
        report["failed_phase"], report["status"] = report["status"], "failed"
        report.update(error=str(exc), finished_utc=utc(), wall_s=time.monotonic() - started)
        with io_slot():
            write_json(directory / "train.progress.json", report)
            write_json(output, report)
        raise
    with io_slot():
        write_json(directory / "train.progress.json", report)
        write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=STUDIES)
    parser.add_argument("--arm", required=True, choices=("S0", "S2a", "E2"))
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1") or torch.cuda.device_count() != 1:
        raise RuntimeError("Organ training requires one physical GPU assigned by the queue")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    study = STUDIES[args.task]
    name = f"{study.output}_{args.arm}"
    directory = OUT / name
    with io_slot():
        directory.mkdir(exist_ok=True, parents=True)
        lock = (directory / "run.lock").open("a+b")
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(study, args.arm, directory, OUT / f"{name}.json")
