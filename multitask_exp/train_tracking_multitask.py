"""Train a fixed association head, then adapt R4f on train-only KITTI-MOTS clips."""

import argparse
import json
import math
import random
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import default_collate

from multitask_exp import train_multitask as base
from multitask_exp.frozen_feature import FrozenYoloFeature
from multitask_exp.lambda_schedule import lambda_for_qp
from multitask_exp.multitask_system import MultiTaskMachineSystem
from multitask_exp.tracking import (TrackAssociationHead, association_pair_count,
                                   instance_embeddings, temporal_association_loss)
from multitask_exp.tracking_data import KittiMOTSTrackClips, TRAIN_SEQUENCES


HEAD_STEPS = 200
FEATURE_LAYER = 17


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def epoch_batch_indices(length, batch_size, seed, epoch):
    """Reconstructible order without consuming the model/QP random streams."""
    order = list(range(length))
    random.Random(seed + epoch * 1000003).shuffle(order)
    return [order[start:start + batch_size] for start in range(0, length, batch_size)]


def deadline_reached(deadline_unix):
    return bool(deadline_unix and time.time() + 120 >= deadline_unix)


def batches(dataset, args, epoch, start=0):
    # No prefetch: next_batch names the next crop actually consumed, including mid-epoch resumes.
    dataset.seed = args.seed + epoch * 1000003
    order = epoch_batch_indices(len(dataset), args.batch_size, args.seed, epoch)
    for index in range(start, len(order)):
        yield index, default_collate([dataset[item] for item in order[index]])


def make_dataset(args):
    dataset = KittiMOTSTrackClips(args.images_root, args.masks_root, split='train',
        group_size=args.group_size, crop_size=args.crop_size, hflip=True, seed=args.seed)
    excluded = set(getattr(args, 'holdout_sequences', ()))
    if excluded:
        dataset.sequences = tuple(s for s in dataset.sequences if s not in excluded)
        dataset.clips = [clip for clip in dataset.clips if clip[0] not in excluded]
        if not dataset.clips:raise ValueError('Holdout leaves no codec training clips')
        from multitask_exp.tracking_data import SEQUENCE_LENGTHS
        dataset.frame_count = sum(SEQUENCE_LENGTHS[s] for s in dataset.sequences)
    return dataset


def raw_association(features, ids, head):
    previous, losses, pairs = None, [], 0
    for index, feature in enumerate(features):
        current = instance_embeddings(feature, ids[:, index], head)
        if previous is not None:
            losses.append(temporal_association_loss(previous, current))
            pairs += association_pair_count(previous, current)
        previous = current
    return torch.stack(losses).mean(), pairs


def head_stage(args, device):
    dataset = make_dataset(args)
    teacher = FrozenYoloFeature(args.seg_weights, args.seg_layer, device)
    first = dataset[0]['frames'][1:2].to(device)
    with torch.no_grad():
        channels = teacher.target(first).shape[1]
    metadata = {'feature_channels': channels, 'embedding_dim': 64, 'feature_layer': args.seg_layer,
                'seg_weights_id': base.sha256(args.seg_weights), 'train_sequences': list(TRAIN_SEQUENCES)}
    head = TrackAssociationHead(channels, 64).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    progress = {'epoch': 1, 'next_batch': 0, 'head_steps': 0, 'positive_pairs': 0,
                'batches_scanned': 0, 'loss_sum': 0.}
    destination = Path(args.tracking_head)
    if destination.is_file():
        saved = torch.load(destination, map_location='cpu', weights_only=False)
        if any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError('Existing tracking head uses different features, weights or training split')
        if saved.get('head_complete') and saved.get('head_steps', 0) >= HEAD_STEPS:
            print('Association head already complete:', saved['head_steps'], flush=True)
            return
        head.load_state_dict(saved['tracking_head_state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        progress = saved['head_progress']
        restore_rng(saved['rng_state'])

    def save():
        base.atomic_save({**metadata, 'tracking_head_state_dict': head.state_dict(),
            'optimizer': optimizer.state_dict(), 'head_progress': progress,
            'head_steps': progress['head_steps'], 'target_head_steps': HEAD_STEPS,
            'head_complete': progress['head_steps'] >= HEAD_STEPS,
            'rng_state': capture_rng()}, destination)
        write_json(Path(args.save_dir) / 'head_status.json', {**metadata, **progress,
            'finished': progress['head_steps'] >= HEAD_STEPS})

    while progress['head_steps'] < HEAD_STEPS:
        for batch_index, batch in batches(dataset, args, progress['epoch'], progress['next_batch']):
            if deadline_reached(args.deadline_unix) or (args.max_steps and progress['head_steps'] >= args.max_steps):
                save()
                return
            frames = batch['frames'][:, 1:].to(device)
            ids = batch['instance_ids'][:, 1:].to(device)
            with torch.no_grad():
                features = [teacher.target(frames[:, index]) for index in range(args.group_size)]
            loss, pairs = raw_association(features, ids, head)
            progress['next_batch'] = batch_index + 1
            progress['batches_scanned'] += 1
            if pairs:
                if not torch.isfinite(loss):
                    raise RuntimeError('Association head produced a nonfinite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                progress['head_steps'] += 1
                progress['positive_pairs'] += pairs
                progress['loss_sum'] += float(loss.detach())
                if progress['head_steps'] % 10 == 0:
                    save()
                    print('HEAD', json.dumps(progress), flush=True)
                if progress['head_steps'] >= HEAD_STEPS:
                    break
        else:
            if progress['epoch'] >= 20:
                save()
                raise RuntimeError('Fewer than 200 valid association updates after 20 train passes')
            progress['epoch'] += 1
            progress['next_batch'] = 0
            continue
        break
    save()


def load_head(args, device):
    saved = torch.load(args.tracking_head, map_location='cpu', weights_only=False)
    if not saved.get('head_complete') or saved.get('head_steps', 0) < HEAD_STEPS:
        raise ValueError('Train the association head for 200 valid updates before adapting the codec')
    if saved['feature_layer'] != args.seg_layer or saved['seg_weights_id'] != base.sha256(args.seg_weights):
        raise ValueError('Tracking head and frozen segmentation feature extractor differ')
    if saved.get('train_sequences') != list(TRAIN_SEQUENCES):
        raise ValueError('Association head has no verified train-only split')
    head = TrackAssociationHead(saved['feature_channels'], saved['embedding_dim']).to(device)
    head.load_state_dict(saved['tracking_head_state_dict'])
    return head, saved


def build(args, device, track_scale=1.):
    source = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
    if source.get('optimizer') is None:
        raise ValueError('R4f init checkpoint must retain Adam state; use last.pth.tar, not epoch-only weights')
    previous = source.get('multitask', {})
    if previous.get('rate_mode') != 'exact' or not math.isfinite(previous.get('seg_scale', float('nan'))):
        raise ValueError('R4f checkpoint must declare exact rate and its segmentation scale')
    if previous.get('seg_layer') != args.seg_layer:
        raise ValueError('Segmentation layer changed from R4f; its seg_scale cannot be reused')
    if previous.get('seg_weights_sha256') not in (None, base.sha256(args.seg_weights)):
        raise ValueError('Segmentation weights changed from R4f; its seg_scale cannot be reused')
    head, head_metadata = load_head(args, device)
    settings = SimpleNamespace(self_check=False, random_init=False, model_path_i=args.image_ckpt,
        model_path_p=args.video_ckpt, init_checkpoint=args.init_checkpoint, det_weights=args.det_weights,
        seg_weights=args.seg_weights, seg_layer=args.seg_layer, det_mode='frozen', rate_mode='exact',
        alpha_det=.5 if args.control else .4, group_size=args.group_size, hflip=True)
    config = base.run_config(settings, previous['seg_scale'])
    config.update(alpha_seg=.5 if args.control else .4, alpha_track=0. if args.control else .2,
        track_scale=track_scale, tracking_head_sha256=base.sha256(args.tracking_head),
        tracking_feature_layer=args.seg_layer, embedding_dim=head_metadata['embedding_dim'],
        feature_channels=head_metadata['feature_channels'], train_sequences=list(TRAIN_SEQUENCES),
        batch_size=args.batch_size, crop_size=args.crop_size, seed=args.seed,
        learning_rate=getattr(args, 'learning_rate', 1e-6),
        amp=args.amp and device.type == 'cuda', split='train', training_dataset='KITTI-MOTS')
    multiplier = getattr(args, 'task_multiplier', 1.)
    if multiplier != 1.:
        config['task_multiplier'] = multiplier
    if getattr(args, 'holdout_sequences', ()):
        config.update(train_sequences=[s for s in TRAIN_SEQUENCES if s not in args.holdout_sequences],
                      codec_holdout_sequences=sorted(args.holdout_sequences))
    matched=getattr(args,'coder_matched',False)
    if matched:
        config.update(training_codec_forward='coder_matched_v2',force_zero_thres=.12,reconstruction_clamp=True)
    image_model, det_teacher, old = base.build_system(settings, config, device)
    system = MultiTaskMachineSystem(old.video_model, old.det_clone, old.seg_branch,
        config['alpha_det'], config['alpha_seg'], config['seg_scale'], det_frozen=old.det_frozen,
        rate_mode='exact', tracking_head=head, alpha_track=config['alpha_track'], track_scale=track_scale,
        force_zero_thres=.12 if matched else None)
    return image_model, det_teacher, system, config


def task_objective(total, rate, multiplier):
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Task multiplier must be positive and finite')
    return rate + multiplier * (total - rate)


def forward(system, image_model, teacher, batch, qp, args, device):
    frames = batch['frames'].to(device)
    ids = batch['instance_ids'].to(device)
    model = partial(system, instance_ids=ids[:, 1:])
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=args.amp and device.type == 'cuda'):
        result = base.forward_group(model, system, image_model, teacher, frames, qp,
                                    lambda_for_qp(qp), args.group_size)
    multiplier = getattr(args, 'task_multiplier', 1.)
    if multiplier != 1.:
        result = (task_objective(result[0], result[1], multiplier), *result[1:])
    return result if len(result) == 5 else (*result, result[0] * 0)


def calibrate(system, image_model, teacher, dataset, args, device):
    fixed_scale = getattr(args, 'track_scale', None)
    if fixed_scale is not None:
        if not math.isfinite(fixed_scale) or fixed_scale <= 0:
            raise ValueError('Fixed tracking scale must be positive and finite')
        system.track_scale = fixed_scale
        return fixed_scale, []
    old_alpha = system.alpha_track
    system.alpha_track = .2
    ratios, records = [], []
    try:
        with torch.no_grad():
            for _, batch in batches(dataset, args, 0):
                if deadline_reached(args.deadline_unix):
                    raise RuntimeError('Deadline reached during train-only tracking calibration')
                values = forward(system, image_model, teacher, batch, (0, 21, 42, 63)[len(ratios) % 4], args, device)
                system.video_model.clear_dpb()
                det, track = float(values[2]), float(values[4])
                if math.isfinite(det) and math.isfinite(track) and det > 0 and track > 1e-8:
                    ratios.append(math.log(det / track))
                    records.append({'d_det': det, 'd_track': track})
                if len(ratios) == 8:
                    break
    finally:
        system.alpha_track = old_alpha
    if len(ratios) != 8:
        raise RuntimeError('Train split did not provide eight positive tracking-calibration batches')
    scale = math.exp(sum(ratios) / len(ratios))
    system.track_scale = scale
    return scale, records


def checkpoint(system, config, optimizer, scaler, progress, history, qp_rng):
    payload = base.evaluation_payload(system, config, len(history))
    payload['frozen_components'].append('tracking_association_head')
    return {**payload,
        'tracking_head_state_dict': system.tracking_head.state_dict(),
        'tracking_config': {key: config[key] for key in ('tracking_feature_layer', 'feature_channels',
            'embedding_dim', 'tracking_head_sha256', 'alpha_track', 'track_scale')},
        'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
        'training_progress': dict(progress), 'training_history': list(history),
        'qp_rng_state': qp_rng.getstate(), 'rng_state': capture_rng()}


def restore_checkpoint(saved, system, config, optimizer, scaler, qp_rng):
    if saved['multitask'] != config:
        raise ValueError('Resume configuration differs; refusing to mix training runs')
    system.video_model.load_state_dict(saved['state_dict'])
    system.tracking_head.load_state_dict(saved['tracking_head_state_dict'])
    optimizer.load_state_dict(saved['optimizer'])
    scaler.load_state_dict(saved['scaler'])
    qp_rng.setstate(saved['qp_rng_state'])
    restore_rng(saved['rng_state'])
    return saved['training_progress'], saved['training_history']


def probe_stage(args, device):
    dataset = make_dataset(args)
    image_model, teacher, system, config = build(args, device)
    scale, records = calibrate(system, image_model, teacher, dataset, args, device)
    config['track_scale'] = scale
    system.train()
    report = None
    for _, batch in batches(dataset, args, 0):
        values = forward(system, image_model, teacher, batch, 42, args, device)
        if not all(bool(torch.isfinite(value)) for value in values) or float(values[4]) <= 1e-8:
            system.video_model.clear_dpb()
            continue
        system.zero_grad(set_to_none=True)
        values[4].backward()
        gradients = [parameter.grad.detach().abs().sum() for parameter in system.video_model.parameters()
                     if parameter.grad is not None]
        gradient = float(torch.stack(gradients).sum()) if gradients else 0.
        if not math.isfinite(gradient) or gradient <= 0:
            raise RuntimeError('Tracking loss did not send a finite nonzero gradient to the codec')
        if any(parameter.grad is not None or parameter.requires_grad for parameter in system.tracking_head.parameters()):
            raise RuntimeError('Association teacher was updated during codec supervision')
        main_loss = float(values[0].detach())
        system.video_model.clear_dpb()
        system.alpha_det, system.alpha_seg, system.alpha_track = .5, .5, 0.
        with torch.no_grad():
            control = forward(system, image_model, teacher, batch, 42, args, device)
        control_loss = float(control[0])
        if abs(main_loss - control_loss) <= 1e-9:
            raise RuntimeError('Tracking architecture and matched control produced identical objectives')
        report = {'passed': True, 'tracking_codec_gradient_l1': gradient,
                  'three_task_loss': main_loss, 'matched_control_loss': control_loss,
                  'losses': [float(value.detach()) for value in values],
                  'head_frozen': True, 'track_scale': scale, 'calibration': records,
                  'multitask': config, 'train_sequences': list(dataset.sequences)}
        break
    if report is None:
        raise RuntimeError('No meaningful tracking batch was available for the codec probe')
    write_json(Path(args.save_dir) / 'probe.json', report)
    print('PROBE', json.dumps(report), flush=True)


def train_stage(args, device):
    dataset = make_dataset(args)
    folder = Path(args.save_dir) / args.run_name
    last = folder / 'last.pth.tar'
    saved = torch.load(last, map_location='cpu', weights_only=False) if last.is_file() else None
    scale = saved['multitask']['track_scale'] if saved else 1.
    image_model, teacher, system, config = build(args, device, scale)
    if saved is None:
        scale, records = calibrate(system, image_model, teacher, dataset, args, device)
        config.update(track_scale=scale, tracking_calibration=records)
    else:
        config['tracking_calibration'] = saved['multitask']['tracking_calibration']
    system.train()
    parameters = tuple(parameter for parameter in system.parameters() if parameter.requires_grad)
    optimizer = torch.optim.Adam(parameters, lr=config['learning_rate'])
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
    qp_rng = random.Random(args.seed)
    progress = {'epoch': 1, 'next_batch': 0, 'global_step': 0, 'epoch_sums': [0.] * 6}
    history = []
    if saved:
        progress, history = restore_checkpoint(saved, system, config, optimizer, scaler, qp_rng)
    else:
        base.restore_optimizer_state(optimizer, parameters, args.init_checkpoint, scaler)

    def save(reason):
        base.atomic_save(checkpoint(system, config, optimizer, scaler, progress, history, qp_rng), last)
        write_json(folder / 'training_history.json', history)
        write_json(folder / 'status.json', {'run_name': args.run_name, **progress,
            'completed_epochs': len(history), 'target_epochs': args.epochs,
            'finished': len(history) >= args.epochs, 'stop_reason': reason,
            'bounded_pilot': bool(args.max_steps), 'multitask': config})

    while progress['epoch'] <= args.epochs:
        for batch_index, batch in batches(dataset, args, progress['epoch'], progress['next_batch']):
            reason = ('deadline' if deadline_reached(args.deadline_unix) else
                      'max_steps' if args.max_steps and progress['global_step'] >= args.max_steps else None)
            if reason:
                save(reason)
                return
            qp = qp_rng.randrange(64)
            optimizer.zero_grad(set_to_none=True)
            values = forward(system, image_model, teacher, batch, qp, args, device)
            if not all(bool(torch.isfinite(value)) for value in values):
                raise RuntimeError('Nonfinite three-task loss; checkpoint remains at the last valid update')
            scaler.scale(values[0]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=not scaler.is_enabled())
            scaler.step(optimizer)
            scaler.update()
            system.video_model.clear_dpb()
            progress['global_step'] += 1
            progress['next_batch'] = batch_index + 1
            for index, value in enumerate((*values, 1.)):
                progress['epoch_sums'][index] += float(value.detach()) if torch.is_tensor(value) else value
            if progress['global_step'] % 25 == 0:
                save('running')
                print('TRAIN', json.dumps({'run_name': args.run_name, **progress, 'qp': qp}), flush=True)
        count = progress['epoch_sums'][-1]
        if count == 0:
            raise RuntimeError('No training batches were consumed')
        record = {'epoch': progress['epoch'], 'global_step': progress['global_step'],
                  'batches': int(count)}
        record.update(zip(('total_loss', 'bpp', 'd_det', 'd_seg', 'd_track'),
                          (value / count for value in progress['epoch_sums'][:5])))
        history.append(record)
        completed_epoch = progress['epoch']
        progress.update(epoch=progress['epoch'] + 1, next_batch=0, epoch_sums=[0.] * 6)
        evaluation = checkpoint(system, config, optimizer, scaler, progress, history, qp_rng)
        base.atomic_save(evaluation, folder / f"epoch_{completed_epoch:04d}.pth")
        save('epoch_complete')
        print('EPOCH', json.dumps(record), flush=True)
    save('complete')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('head', 'probe', 'train'), required=True)
    for name in ('images-root', 'masks-root', 'seg-weights', 'tracking-head', 'save-dir'):
        parser.add_argument('--' + name, required=True)
    for name in ('det-weights', 'image-ckpt', 'video-ckpt', 'init-checkpoint'):
        parser.add_argument('--' + name)
    parser.add_argument('--run-name', default='R5t')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--deadline-unix', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--group-size', type=int, default=2)
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--seg-layer', type=int, default=FEATURE_LAYER)
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--coder-matched',action='store_true',
                        help='Match the evaluation coder: force-zero threshold 0.12 and clipped reconstruction')
    parser.add_argument('--holdout-sequences',nargs='+',choices=TRAIN_SEQUENCES,default=[],
                        help='Train sequences excluded from codec updates and new scale calibration')
    parser.add_argument('--track-scale',type=float,default=None,
                        help='Reuse an already calibrated positive tracking scale')
    parser.add_argument('--learning-rate', type=float, default=1e-6)
    parser.add_argument('--task-multiplier', type=float, default=1.,
                        help='Scale all task terms together while retaining the original rate term')
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    parser.set_defaults(amp=True)
    args = parser.parse_args(argv)
    if any(not math.isfinite(v) or v <= 0 for v in (args.learning_rate, args.task_multiplier)):
        parser.error('learning-rate and task-multiplier must be positive and finite')
    if args.epochs < 1 or args.max_steps < 0 or args.batch_size < 1 or args.group_size < 2:
        parser.error('epochs/batch-size must be positive, max-steps nonnegative and group-size >=2')
    if args.stage != 'head' and any(getattr(args, key) is None for key in
            ('det_weights', 'image_ckpt', 'video_ckpt', 'init_checkpoint')):
        parser.error('probe/train require detector, image/video and R4f init checkpoints')
    if args.stage == 'probe' and args.control:
        parser.error('probe verifies the active third task; omit --control')
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(args.seed)
    {'head': head_stage, 'probe': probe_stage, 'train': train_stage}[args.stage](args, device)


if __name__ == '__main__':
    main()
