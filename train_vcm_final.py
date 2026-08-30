#!/usr/bin/env python3
import argparse
import contextlib
import copy
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dcvc_rt', default=str(Path(__file__).resolve().parent))
    p.add_argument('--yolo_repo', required=True)
    p.add_argument('--yolo_weights', required=True)
    p.add_argument('--vimeo_root', required=True)
    p.add_argument('--image_ckpt', required=True)
    p.add_argument('--video_ckpt', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--lambda_min', type=float, default=1.0)
    p.add_argument('--lambda_max', type=float, default=64.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--early_stopping_patience', type=int, default=0)
    p.add_argument('--early_stopping_min_delta', type=float, default=1e-4)
    p.add_argument('--lr_video', type=float, default=1e-6)
    p.add_argument('--lr_yolo', type=float, default=1e-6)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--crop_size', type=int, default=256)
    p.add_argument('--p_frames', type=int, default=6)
    p.add_argument('--batch_per_gpu', type=int, default=2)
    p.add_argument('--grad_accum', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--qp_min', type=int, default=0)
    p.add_argument('--qp_max', type=int, default=63)
    p.add_argument('--qp_sampling', choices=('uniform', 'three_band'), default='uniform')
    p.add_argument('--save_every', type=int, default=0)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--max_train_samples', type=int, default=0)
    p.add_argument('--max_val_samples', type=int, default=100)
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--val_qps', type=str, default='0,21,42,63')
    p.add_argument('--eval_qps', type=str, default='0,8,16,24,32,40,48,56,63')
    p.add_argument('--resume', type=str, default='')
    p.add_argument('--model_ckpt', type=str, default='')
    p.add_argument('--eval_only', type=int, default=0)
    p.add_argument('--eval_baseline', type=int, default=0)
    p.add_argument('--comet', type=int, default=0)
    p.add_argument('--comet_project', default='dcvc-rt-vcm')
    return p.parse_args()


def setup_ddp(seed):
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)
    return rank, world, local_rank, device


def is_main():
    return dist.get_rank() == 0


def cleanup():
    dist.barrier()
    dist.destroy_process_group()


QP_OFFSETS = (0, 8, 0, 4, 0, 4, 0, 4)
DISTORTION_WEIGHTS = (0.5, 1.2, 0.5, 0.9)
THREE_BAND_SAMPLING = ((0, 8, 0.25), (9, 32, 0.40), (33, 63, 0.35))
METRIC_KEYS = ('loss', 'bpp', 'feature_mse', 'weighted_feature_mse',
               'lambda_distortion', 'psnr')


def lambda_for_qp(qp, args):
    if not args.qp_min <= qp <= args.qp_max:
        raise ValueError(f'QP {qp} is outside [{args.qp_min}, {args.qp_max}]')
    position = (qp - args.qp_min) / (args.qp_max - args.qp_min)
    return args.lambda_min * (args.lambda_max / args.lambda_min) ** position


def sample_base_qp(args, rng=random):
    if args.qp_sampling == 'uniform':
        return rng.randint(args.qp_min, args.qp_max)
    value = rng.random()
    cumulative = 0.0
    for low, high, probability in THREE_BAND_SAMPLING:
        cumulative += probability
        if value < cumulative:
            return rng.randint(low, high)
    return rng.randint(THREE_BAND_SAMPLING[-1][0], THREE_BAND_SAMPLING[-1][1])


def sampling_config(args):
    if args.qp_sampling == 'uniform':
        return {'strategy': 'uniform', 'range': [args.qp_min, args.qp_max]}
    return {
        'strategy': 'three_band',
        'bands': [
            {'range': [low, high], 'probability': probability}
            for low, high, probability in THREE_BAND_SAMPLING
        ],
    }


def qp_band_name(qp):
    for low, high, _ in THREE_BAND_SAMPLING:
        if low <= qp <= high:
            return f'{low}_{high}'
    raise ValueError(f'QP {qp} is outside the three configured bands')


def sampler_check(args, sample_count=10000):
    rng = random.Random(args.seed)
    counts = [0] * (args.qp_max + 1)
    for _ in range(sample_count):
        counts[sample_base_qp(args, rng)] += 1
    result = {
        'sample_count': sample_count,
        'base_qp_counts': counts,
        'sampling_config': sampling_config(args),
    }
    if args.qp_sampling == 'three_band':
        observed = []
        for low, high, expected in THREE_BAND_SAMPLING:
            probability = sum(counts[low:high + 1]) / sample_count
            observed.append({'range': [low, high], 'expected': expected, 'observed': probability})
            if abs(probability - expected) > 0.03:
                raise RuntimeError(f'Three-band sampler check failed: {observed}')
        result['observed_bands'] = observed
    return result


def synchronized_random_qp(args, device):
    qp = sample_base_qp(args) if is_main() else 0
    value = torch.tensor(qp, device=device)
    dist.broadcast(value, 0)
    return int(value.item())


def get_state_dict(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if 'state_dict' in checkpoint:
        checkpoint = checkpoint['state_dict']
    if 'net' in checkpoint:
        checkpoint = checkpoint['net']
    consume_prefix_in_state_dict_if_present(checkpoint, prefix='module.')
    return checkpoint


class VimeoSeptuplet(Dataset):
    def __init__(self, root, split='train', crop=256, p_frames=6, max_samples=0):
        self.root = Path(root)
        self.seq_root = self.root / 'sequences'
        split_file = self.root / ('sep_trainlist.txt' if split == 'train' else 'sep_testlist.txt')
        if not split_file.exists():
            raise FileNotFoundError(
                f'Missing required split file: {split_file}. '
                'Validation must not silently fall back to the training list.'
            )
        self.items = [x.strip() for x in split_file.read_text().splitlines() if x.strip()]
        if max_samples and max_samples > 0:
            self.items = self.items[:max_samples]
        self.train = split == 'train'
        self.crop = crop
        self.num_frames = 1 + p_frames
        assert self.num_frames <= 7

    def __len__(self):
        return len(self.items)

    @staticmethod
    def load_rgb(path):
        with Image.open(path) as im:
            arr = np.asarray(im.convert('RGB'), dtype=np.uint8).copy()
        return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)

    def __getitem__(self, idx):
        d = self.seq_root / self.items[idx]
        frames = [self.load_rgb(d / f'im{i}.png') for i in range(1, self.num_frames + 1)]
        _, H, W = frames[0].shape
        c = self.crop
        if H < c or W < c:
            raise RuntimeError(f'Frame smaller than crop: {d} -> {H}x{W}, crop={c}')
        if self.train:
            top = random.randint(0, H - c)
            left = random.randint(0, W - c)
            flip = random.random() < 0.5
        else:
            top = (H - c) // 2
            left = (W - c) // 2
            flip = False
        out = []
        for x in frames:
            x = x[:, top:top+c, left:left+c]
            if flip:
                x = torch.flip(x, dims=[2])
            out.append(x)
        return torch.stack(out, 0)  # [T,3,H,W]


def load_yolo_front(yolo_repo, weights, device, n_layers=5):
    sys.path.insert(0, str(yolo_repo))
    # torch>=2.6 defaults to weights_only=True; YOLOv5 .pt stores a model object.
    ckpt = torch.load(weights, map_location='cpu', weights_only=False)
    core = ckpt.get('ema', None)
    if core is None:
        core = ckpt['model']
    core = core.float().eval()
    seq = core.model
    teacher = nn.Sequential(*[copy.deepcopy(seq[i]) for i in range(n_layers)]).to(device).eval()
    student = nn.Sequential(*[copy.deepcopy(seq[i]) for i in range(n_layers)]).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, student


def freeze_bn(module):
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)


def ste_round(x):
    return x + (torch.round(x) - x).detach()


def normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def gaussian_bits(symbols, scales, mask):
    # Match DCVC-RT GaussianEncoder coding range: scale_min=.11, scale_max=16.
    with torch.autocast(device_type='cuda', enabled=False):
        s = scales.float().clamp(0.11, 16.0)
        y = symbols.float()
        upper = normal_cdf((y + 0.5) / s)
        lower = normal_cdf((y - 0.5) / s)
        prob = (upper - lower).clamp_min(1e-9)
        bits = -torch.log2(prob)
        return bits * mask.float()


def z_bits(model, z_hat, qp):
    B = z_hat.shape[0]
    idx = torch.full((B,), int(qp), dtype=torch.long, device=z_hat.device)
    with torch.autocast(device_type='cuda', enabled=False):
        z = z_hat.float()
        upper = model.bit_estimator_z(z + 0.5, idx)
        lower = model.bit_estimator_z(z - 0.5, idx)
        prob = (upper - lower).clamp_min(1e-9)
        return -torch.log2(prob)


def masked_quant_train(y, scales, means, mask):
    scales_hat = scales * mask
    means_hat = means * mask
    y_res = (y - means_hat) * mask
    y_q = ste_round(y_res).clamp(-128.0, 127.0)
    y_hat = y_q + means_hat
    return y_q, y_hat, scales_hat


class VCMSystem(nn.Module):
    INDEX_MAP = [0, 1, 0, 2, 0, 2, 0, 2]
    DISTORTION_WEIGHTS = DISTORTION_WEIGHTS

    def __init__(self, p_net, student_front):
        super().__init__()
        self.p_net = p_net
        self.student_front = student_front

    def p_frame_forward(self, x, qp):
        m = self.p_net
        q_encoder = m.q_encoder[qp:qp+1]
        q_decoder = m.q_decoder[qp:qp+1]
        q_feature = m.q_feature[qp:qp+1]
        q_recon = m.q_recon[qp:qp+1]

        ref_feature = m.apply_feature_adaptor()
        ctx, ctx_t = m.feature_extractor(ref_feature, q_feature)
        y = m.encoder(x, ctx, q_encoder)

        hyper_inp = m.pad_for_y(y)
        z = m.hyper_encoder(hyper_inp)
        z_hat = ste_round(z).clamp(-128.0, 127.0)

        common_params = m.res_prior_param_decoder(z_hat, ctx_t)
        y_scaled, q_dec, scales, means = m.separate_prior_for_video_encoding(common_params, y)
        B, C, H_y, W_y = y_scaled.shape
        mask0, mask1 = m.get_mask_2x(B, C, H_y, W_y, y_scaled.dtype, y_scaled.device)

        yq0, yh0, s0 = masked_quant_train(y_scaled, scales, means, mask0)
        cat_params = torch.cat((yh0, common_params), dim=1)
        scales1, means1 = m.y_spatial_prior(cat_params).chunk(2, 1)
        yq1, yh1, s1 = masked_quant_train(y_scaled, scales1, means1, mask1)

        y_hat = (yh0 + yh1) * q_dec
        x_hat, feature = m.get_recon_and_feature(y_hat, ctx, q_decoder, q_recon)

        by0 = gaussian_bits(yq0, s0, mask0).flatten(1).sum(1)
        by1 = gaussian_bits(yq1, s1, mask1).flatten(1).sum(1)
        bz = z_bits(m, z_hat, qp).flatten(1).sum(1)
        pixel_num = x.shape[-2] * x.shape[-1]
        bpp = (by0 + by1 + bz) / pixel_num

        # Keep temporal graph across P frames (BPTT over this short clip).
        m.add_ref_frame(feature=feature, frame=x_hat)
        return x_hat, bpp

    def forward(self, x0_hat_yuv, p_yuv, p_rgb, teacher_feats, base_qp, lambda_machine):
        m = self.p_net
        m.clear_dpb()
        m.set_curr_poc(0)
        m.add_ref_frame(feature=None, frame=x0_hat_yuv)

        loss_terms = []
        rate_terms = []
        feat_terms = []
        weighted_feat_terms = []
        lambda_distortion_terms = []
        psnr_terms = []

        T = p_yuv.shape[1]
        for t in range(T):
            frame_idx = t + 1
            fa_idx = self.INDEX_MAP[frame_idx % 8]
            curr_qp = m.shift_qp(int(base_qp), fa_idx)
            x_hat_yuv, bpp_vec = self.p_frame_forward(p_yuv[:, t], curr_qp)
            x_hat_rgb = ycbcr2rgb(x_hat_yuv, clamp=True)
            feat_hat = self.student_front(x_hat_rgb)
            feat_loss = F.mse_loss(feat_hat.float(), teacher_feats[:, t].float(), reduction='mean')
            rate = bpp_vec.mean()
            mse_rgb = F.mse_loss(x_hat_rgb.float(), p_rgb[:, t].float(), reduction='mean')
            psnr = -10.0 * torch.log10(mse_rgb.clamp_min(1e-12))
            distortion_weight = self.DISTORTION_WEIGHTS[t % len(self.DISTORTION_WEIGHTS)]
            weighted_feat = distortion_weight * feat_loss
            lambda_distortion = float(lambda_machine) * weighted_feat
            loss_terms.append(rate + lambda_distortion)
            rate_terms.append(rate)
            feat_terms.append(feat_loss)
            weighted_feat_terms.append(weighted_feat)
            lambda_distortion_terms.append(lambda_distortion)
            psnr_terms.append(psnr)

        return {
            'loss': torch.stack(loss_terms).mean(),
            'bpp': torch.stack(rate_terms).mean(),
            'feature_mse': torch.stack(feat_terms).mean(),
            'weighted_feature_mse': torch.stack(weighted_feat_terms).mean(),
            'lambda_distortion': torch.stack(lambda_distortion_terms).mean(),
            'psnr': torch.stack(psnr_terms).mean(),
        }


def intra_reconstruct(i_net, x_yuv, qp):
    # Frozen reconstruction-only path; no entropy-coder extension needed.
    curr_q_enc = i_net.q_scale_enc[qp:qp+1]
    curr_q_dec = i_net.q_scale_dec[qp:qp+1]
    y = i_net.enc(x_yuv, curr_q_enc)
    y_pad = i_net.pad_for_y(y)
    z = i_net.hyper_enc(y_pad)
    z_hat = torch.round(z).clamp(-128.0, 127.0)
    params = i_net.hyper_dec(z_hat)
    params = i_net.y_prior_fusion(params)
    _, _, yH, yW = y.shape
    params = params[:, :, :yH, :yW].contiguous()
    *_, y_hat = i_net.compress_prior_4x(
        y, params,
        i_net.y_spatial_prior_reduction,
        i_net.y_spatial_prior_adaptor_1,
        i_net.y_spatial_prior_adaptor_2,
        i_net.y_spatial_prior_adaptor_3,
        i_net.y_spatial_prior,
    )
    return i_net.dec(y_hat, curr_q_dec).clamp(0.0, 1.0)


def empty_metric_sums():
    return {key: 0.0 for key in METRIC_KEYS}


def accumulate_metrics(sums, output, batch_size):
    for key in METRIC_KEYS:
        sums[key] += float(output[key].detach().item()) * batch_size


def reduce_metrics(sums, count, device):
    vec = torch.tensor([sums[key] for key in METRIC_KEYS] + [count],
                       device=device, dtype=torch.float64)
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    count_total = float(vec[-1].item())
    if count_total == 0:
        return {**{key: float('nan') for key in METRIC_KEYS},
                'lambda_distortion_over_rate': float('nan'), 'sample_count': 0}
    metrics = {key: float(vec[index].item() / count_total)
               for index, key in enumerate(METRIC_KEYS)}
    metrics['lambda_distortion_over_rate'] = (
        metrics['lambda_distortion'] / max(metrics['bpp'], 1e-12)
    )
    metrics['sample_count'] = int(count_total)
    return metrics


def reduce_histogram(counts, device):
    values = torch.tensor(counts, device=device, dtype=torch.int64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return [int(value) for value in values.cpu().tolist()]


def make_loaders(args, rank, world):
    train_ds = VimeoSeptuplet(args.vimeo_root, 'train', args.crop_size, args.p_frames,
                              args.max_train_samples)
    val_ds = VimeoSeptuplet(args.vimeo_root, 'val', args.crop_size, args.p_frames,
                            args.max_val_samples)
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False)
    common = dict(batch_size=args.batch_per_gpu, num_workers=args.num_workers,
                  pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, sampler=train_sampler, drop_last=True, **common)
    val_loader = DataLoader(val_ds, sampler=val_sampler, drop_last=False, **common)
    return train_loader, val_loader, train_sampler, train_ds, val_ds


def prepare_batch(frames, device, i_net, teacher, base_qp, use_amp):
    frames = frames.to(device, non_blocking=True)  # [B,1+T,3,H,W] RGB
    x0_rgb = frames[:, 0]
    p_rgb = frames[:, 1:]
    with torch.no_grad():
        x0_yuv = rgb2ycbcr(x0_rgb)
        p_yuv = torch.stack([rgb2ycbcr(p_rgb[:, t]) for t in range(p_rgb.shape[1])], dim=1)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
            x0_hat = intra_reconstruct(i_net, x0_yuv, int(base_qp))
            feats = [teacher(p_rgb[:, t]) for t in range(p_rgb.shape[1])]
        teacher_feats = torch.stack(feats, dim=1)
    return x0_hat, p_yuv, p_rgb, teacher_feats


@torch.no_grad()
def validate(system, i_net, teacher, loader, device, args, fixed_qp):
    system.eval()
    freeze_bn(system.module.student_front)
    sums = empty_metric_sums()
    count = 0
    qp = int(fixed_qp)
    for frames in loader:
        x0_hat, p_yuv, p_rgb, teacher_feats = prepare_batch(frames, device, i_net, teacher, qp, bool(args.amp))
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=bool(args.amp)):
            out = system(x0_hat, p_yuv, p_rgb, teacher_feats, qp, lambda_for_qp(qp, args))
        bs = frames.shape[0]
        accumulate_metrics(sums, out, bs)
        count += bs
    return reduce_metrics(sums, count, device)


def validate_qp_grid(system, i_net, teacher, loader, device, args, qps):
    """Run the complete validation loader once for every fixed base QP."""
    by_qp = {}
    for qp in qps:
        metrics = validate(system, i_net, teacher, loader, device, args, fixed_qp=qp)
        metrics['base_qp'] = qp
        metrics['lambda'] = lambda_for_qp(qp, args)
        metrics['validation_dataset_samples'] = len(loader.dataset)
        metrics['distributed_padding_samples'] = metrics['sample_count'] - len(loader.dataset)
        if metrics['sample_count'] < len(loader.dataset):
            raise RuntimeError(f'Validation QP {qp} did not cover the complete validation dataset')
        by_qp[str(qp)] = metrics
        if is_main():
            print(f'FULL VALIDATION QP {qp}: {json.dumps(metrics)}', flush=True)

    macro = {
        key: sum(by_qp[str(qp)][key] for qp in qps) / len(qps)
        for key in METRIC_KEYS
    }
    macro['lambda_distortion_over_rate'] = (
        macro['lambda_distortion'] / max(macro['bpp'], 1e-12)
    )
    macro['sample_count'] = sum(by_qp[str(qp)]['sample_count'] for qp in qps)
    macro['samples_per_qp'] = {str(qp): by_qp[str(qp)]['sample_count'] for qp in qps}
    return macro, by_qp


def save_epoch_plot(history_path, output_path):
    rows = [
        json.loads(line)
        for line in history_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if not rows:
        return
    epochs = [row.get('epoch_number', row['epoch'] + 1) for row in rows]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, metric, title in zip(
        axes,
        ('loss', 'bpp', 'feature_mse'),
        ('Total Loss', 'BPP', 'Feature MSE'),
    ):
        axis.plot(epochs, [row['train'][metric] for row in rows], 'o-', label='Train')
        axis.plot(epochs, [row['val'][metric] for row in rows], 's--', label='Validation')
        axis.set(xlabel='Epoch', ylabel=title, title=title)
        axis.grid(alpha=0.3)
        axis.legend()
    figure.suptitle('Random QP 0..63 — mapped lambda 1..64')
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(figure)


def save_qp_diagnostics(epoch_number, train_by_qp, val_by_qp, csv_path, plot_path):
    qps = [int(qp) for qp in val_by_qp]
    rows = []
    for scope, values in (('train', train_by_qp), ('validation', val_by_qp)):
        for qp in qps:
            metrics = values[str(qp)]
            rows.append({
                'epoch': epoch_number,
                'scope': scope,
                'base_qp': qp,
                'lambda': metrics.get('lambda'),
                'sample_count': metrics['sample_count'],
                'estimated_bpp_R': metrics['bpp'],
                'feature_mse_D': metrics['feature_mse'],
                'weighted_feature_mse_wD': metrics['weighted_feature_mse'],
                'lambda_wD': metrics['lambda_distortion'],
                'lambda_wD_over_R': metrics['lambda_distortion_over_rate'],
                'total_loss': metrics['loss'],
            })
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, 'a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        if not exists:
            writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for scope, values, style in (
        ('Train', train_by_qp, 'o--'),
        ('Validation', val_by_qp, 's-'),
    ):
        axes[0].plot(qps, [values[str(qp)]['bpp'] for qp in qps], style,
                     label=f'{scope} R')
        axes[0].plot(qps, [values[str(qp)]['lambda_distortion'] for qp in qps], style,
                     label=f'{scope} lambda*wD')
        axes[1].plot(qps, [values[str(qp)]['lambda_distortion_over_rate'] for qp in qps],
                     style, label=scope)
    axes[0].set(xlabel='Base QP', ylabel='Value', title='Rate and task term')
    axes[1].set(xlabel='Base QP', ylabel='lambda*wD / R', title='Loss balance')
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.suptitle(f'Fixed-QP diagnostics — epoch {epoch_number}')
    figure.tight_layout()
    figure.savefig(plot_path, dpi=180, bbox_inches='tight')
    plt.close(figure)


def main():
    args = parse_args()
    if not 0 <= args.qp_min < args.qp_max <= 63:
        raise ValueError('QP range must satisfy 0 <= qp_min < qp_max <= 63')
    if not 0 < args.lambda_min < args.lambda_max:
        raise ValueError('Lambda range must satisfy 0 < lambda_min < lambda_max')
    if args.save_every < 0:
        raise ValueError('save_every must be non-negative')
    if args.qp_sampling == 'three_band' and (args.qp_min, args.qp_max) != (0, 63):
        raise ValueError('three_band sampling requires qp_min=0 and qp_max=63')
    val_qps = list(dict.fromkeys(int(x) for x in args.val_qps.split(',') if x.strip()))
    if not val_qps or any(qp < args.qp_min or qp > args.qp_max for qp in val_qps):
        raise ValueError('val_qps must contain QPs inside the configured training range')
    rank, world, local_rank, device = setup_ddp(args.seed)

    sys.path.insert(0, args.dcvc_rt)
    global DMC, DMCI, rgb2ycbcr, ycbcr2rgb
    from src.models.video_model import DMC
    from src.models.image_model import DMCI
    from src.utils.transforms import rgb2ycbcr, ycbcr2rgb

    out_dir = Path(args.output_dir)
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir/'config.json').write_text(json.dumps(vars(args), indent=2))
        check = sampler_check(args)
        (out_dir/'sampler_10000_check.json').write_text(
            json.dumps(check, indent=2), encoding='utf-8'
        )
        print('SAMPLER 10000 CHECK:', json.dumps(check), flush=True)

    experiment = None
    if is_main() and args.comet:
        try:
            import comet_ml
            experiment = comet_ml.start(
                project_name=args.comet_project,
                experiment_config=comet_ml.ExperimentConfig(
                    name=out_dir.name,
                    parse_args=False,
                ),
            )
            experiment.log_parameters(vars(args))
            print('COMET: enabled', flush=True)
        except Exception as exc:
            print('COMET DISABLED:', repr(exc), flush=True)

    teacher, student = load_yolo_front(args.yolo_repo, args.yolo_weights, device, 5)
    freeze_bn(student)

    i_net = DMCI().to(device)
    i_net.load_state_dict(get_state_dict(args.image_ckpt), strict=True)
    i_net.eval()
    for p in i_net.parameters(): p.requires_grad_(False)

    p_net = DMC().to(device)
    p_net.load_state_dict(get_state_dict(args.video_ckpt), strict=True)
    actual_offsets = tuple(p_net.qp_shift[index] for index in VCMSystem.INDEX_MAP)
    if actual_offsets != QP_OFFSETS:
        raise RuntimeError(f'DCVC-RT QP offsets are {actual_offsets}, expected {QP_OFFSETS}')

    start_epoch = 0
    best_val = float('inf')
    bad_epochs = 0
    resume_obj = None
    model_ckpt = args.model_ckpt or args.resume
    if model_ckpt:
        resume_obj = torch.load(model_ckpt, map_location='cpu', weights_only=False)
        if 'p_net' in resume_obj:
            p_net.load_state_dict(resume_obj['p_net'], strict=True)
        if 'student_front' in resume_obj:
            student.load_state_dict(resume_obj['student_front'], strict=True)
        if args.resume:
            saved_args = resume_obj.get('args', {})
            for key in ('qp_min', 'qp_max', 'lambda_min', 'lambda_max', 'p_frames'):
                if float(saved_args.get(key, float('nan'))) != float(getattr(args, key)):
                    raise RuntimeError(f'Resume checkpoint uses a different {key}')
            if tuple(resume_obj.get('qp_offsets', ())) != QP_OFFSETS:
                raise RuntimeError('Resume checkpoint uses different hierarchical QP offsets')
            if tuple(resume_obj.get('distortion_weights', ())) != DISTORTION_WEIGHTS:
                raise RuntimeError('Resume checkpoint uses different distortion weights')
            saved_sampling = resume_obj.get('sampling_config', {})
            saved_strategy = saved_sampling.get('strategy')
            if saved_strategy is None:
                legacy_sampling = resume_obj.get('qp_sampling', ())
                saved_strategy = (
                    legacy_sampling[0]
                    if legacy_sampling and isinstance(legacy_sampling[0], str)
                    else 'uniform'
                )
            if saved_strategy != args.qp_sampling:
                raise RuntimeError(
                    f'Resume checkpoint sampling is {saved_strategy}, requested {args.qp_sampling}'
                )
            if not bool(resume_obj.get('epoch_complete', False)):
                raise RuntimeError(
                    'Refusing to resume a legacy/partial checkpoint because epoch_complete=True '
                    'is not recorded. Start from a clean output directory or a verified full-epoch checkpoint.'
                )
            start_epoch = int(resume_obj.get('epoch', -1)) + 1
            best_val = float(resume_obj.get('best_val', best_val))
            bad_epochs = int(resume_obj.get('bad_epochs', 0))
            expected_protocol = {
                'type': 'full_validation_set_per_fixed_qp',
                'qps': val_qps,
                'configured_max_samples_per_qp': args.max_val_samples,
            }
            saved_protocol = resume_obj.get('validation_protocol', {})
            protocol_matches = all(
                saved_protocol.get(key) == value for key, value in expected_protocol.items()
            )
            if not protocol_matches:
                best_val = float('inf')
                bad_epochs = 0
                if is_main():
                    print('RESET BEST VAL: validation protocol changed to full fixed-QP passes', flush=True)

    system_raw = VCMSystem(p_net, student).to(device)
    system = DDP(system_raw, device_ids=[local_rank], output_device=local_rank,
                 broadcast_buffers=False, find_unused_parameters=False)

    train_loader, val_loader, train_sampler, train_ds, val_ds = make_loaders(args, rank, world)

    # Ground-truth dataset accounting for THIS attached Kaggle dataset.
    if is_main():
        dataset_info = {
            'train_list_sequences': len(train_ds),
            'val_list_sequences': len(val_ds),
            'world_size': world,
            'batch_per_gpu': args.batch_per_gpu,
            'grad_accum': args.grad_accum,
            'p_frames': args.p_frames,
            'frames_loaded_per_sequence': 1 + args.p_frames,
            'train_sampler_samples_per_rank': int(train_sampler.num_samples),
            'train_sampler_total_size': int(train_sampler.total_size),
            'train_loader_batches_per_rank': len(train_loader),
            'effective_train_sequences_per_full_epoch': (
                len(train_loader) * args.batch_per_gpu * world
            ),
            'validation_sequences': len(val_ds),
            'validation_fixed_qps': val_qps,
            'validation_passes_per_epoch': len(val_qps),
            'validation_sequence_evaluations_per_epoch': len(val_ds) * len(val_qps),
            'note': (
                'max_train_samples=0 means all lines in the attached sep_trainlist.txt; '
                'it does not imply a particular official Vimeo-90K split size.'
            ),
        }
        (out_dir/'dataset_info.json').write_text(
            json.dumps(dataset_info, indent=2), encoding='utf-8'
        )
        print('DATASET INFO:', json.dumps(dataset_info), flush=True)

    if args.eval_only:
        qps = [int(x) for x in args.eval_qps.split(',') if x.strip()]
        rows = []
        for qp in qps:
            metrics = validate(system, i_net, teacher, val_loader, device, args, fixed_qp=qp)
            if is_main():
                row = {'base_qp':qp, **metrics}
                rows.append(row)
                print('EVAL', row, flush=True)
        if is_main():
            (out_dir/'eval_sweep.json').write_text(json.dumps(rows, indent=2))
            with open(out_dir/'eval_sweep.csv','w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader(); w.writerows(rows)
        if experiment is not None:
            experiment.end()
        cleanup(); return

    params_video = [p for p in system.module.p_net.parameters() if p.requires_grad]
    params_yolo = [p for p in system.module.student_front.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam([
        {'params':params_video, 'lr':args.lr_video},
        {'params':params_yolo, 'lr':args.lr_yolo},
    ], weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=bool(args.amp))

    if args.resume and resume_obj is not None:
        if 'optimizer' in resume_obj: optimizer.load_state_dict(resume_obj['optimizer'])
        if 'scaler' in resume_obj: scaler.load_state_dict(resume_obj['scaler'])
        rank_states = resume_obj.get('rng_states_by_rank')
        if rank_states and len(rank_states) != world:
            raise RuntimeError('Resume requires the same DDP world size used by the checkpoint')
        rng_state = rank_states[rank] if rank_states else resume_obj.get('rng_state')
        if rng_state:
            random.setstate(rng_state['python'])
            np.random.set_state(rng_state['numpy'])
            torch.set_rng_state(rng_state['torch_cpu'])
            torch.cuda.set_rng_state_all(rng_state['torch_cuda'])

    history_path = out_dir/'history.jsonl'
    history_csv_path = out_dir/'history.csv'
    qp_diagnostics_csv_path = out_dir/'qp_diagnostics.csv'
    epoch_metrics_dir = out_dir/'epoch_metrics'
    epoch_plots_dir = out_dir/'epoch_plots'
    checkpoints_dir = out_dir/'checkpoints'

    global_step = int(resume_obj.get('global_step', 0)) if (args.resume and resume_obj is not None) else 0
    optimizer_step = int(resume_obj.get('optimizer_step', 0)) if (args.resume and resume_obj is not None) else 0
    cumulative_base_qp_histogram = list(
        resume_obj.get('cumulative_base_qp_histogram', [0] * (args.qp_max + 1))
        if (args.resume and resume_obj is not None) else [0] * (args.qp_max + 1)
    )
    cumulative_effective_qp_histogram = list(
        resume_obj.get('cumulative_effective_qp_histogram', [0] * 72)
        if (args.resume and resume_obj is not None) else [0] * 72
    )

    if is_main():
        epoch_metrics_dir.mkdir(parents=True, exist_ok=True)
        epoch_plots_dir.mkdir(parents=True, exist_ok=True)
        if args.save_every:
            checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            # Fresh run: never append to stale histories from an older experiment.
            history_path.write_text('', encoding='utf-8')
            if history_csv_path.exists():
                history_csv_path.unlink()
            if qp_diagnostics_csv_path.exists():
                qp_diagnostics_csv_path.unlink()
            for p in epoch_metrics_dir.glob('epoch_*.json'):
                p.unlink()

    dist.barrier()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        system.train()
        freeze_bn(system.module.student_front)
        sums = empty_metric_sums()
        train_qp_sums = {qp: empty_metric_sums() for qp in val_qps}
        train_qp_counts = {qp: 0 for qp in val_qps}
        train_band_sums = {qp_band_name(low): empty_metric_sums()
                           for low, _, _ in THREE_BAND_SAMPLING}
        train_band_counts = {name: 0 for name in train_band_sums}
        base_qp_histogram = [0] * (args.qp_max + 1)
        effective_qp_histogram = [0] * 72
        count = 0
        epoch_steps = 0
        epoch_optimizer_steps = 0
        gradient_norm_sum = 0.0
        epoch_start_time = time.time()
        should_stop = False

        for it, frames in enumerate(train_loader):
            base_qp = synchronized_random_qp(args, device)
            lambda_machine = lambda_for_qp(base_qp, args)
            x0_hat, p_yuv, p_rgb, teacher_feats = prepare_batch(frames, device, i_net, teacher, base_qp, bool(args.amp))
            # Correct gradient normalization for the final incomplete accumulation group.
            remainder = len(train_loader) % args.grad_accum
            in_final_remainder = remainder > 0 and it >= (len(train_loader) - remainder)
            accum_divisor = remainder if in_final_remainder else args.grad_accum

            do_step = ((it + 1) % args.grad_accum == 0) or (it + 1 == len(train_loader))
            sync_ctx = contextlib.nullcontext() if do_step else system.no_sync()
            with sync_ctx:
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=bool(args.amp)):
                    out = system(x0_hat, p_yuv, p_rgb, teacher_feats, base_qp, lambda_machine)
                    scaled_loss = out['loss'] / float(accum_divisor)
                scaler.scale(scaled_loss).backward()

            if do_step:
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(system.parameters(), args.grad_clip)
                gradient_norm_sum += float(gradient_norm.detach().item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                epoch_optimizer_steps += 1

            bs = frames.shape[0]
            accumulate_metrics(sums, out, bs)
            if base_qp in train_qp_sums:
                accumulate_metrics(train_qp_sums[base_qp], out, bs)
                train_qp_counts[base_qp] += bs
            band = qp_band_name(base_qp)
            accumulate_metrics(train_band_sums[band], out, bs)
            train_band_counts[band] += bs
            base_qp_histogram[base_qp] += bs
            for offset in QP_OFFSETS[1:1 + args.p_frames]:
                effective_qp_histogram[base_qp + offset] += bs
            count += bs
            global_step += 1
            epoch_steps += 1

            if is_main() and global_step % 20 == 0:
                print(f"epoch={epoch} step={global_step} qp={base_qp} "
                      f"loss={out['loss'].item():.6f} bpp={out['bpp'].item():.6f} "
                      f"feat={out['feature_mse'].item():.6e} lambda={lambda_machine:.6f} "
                      f"psnr={out['psnr'].item():.3f}", flush=True)

            if args.max_steps and global_step >= args.max_steps:
                break

        train_m = reduce_metrics(sums, count, device)
        train_by_band = {
            name: reduce_metrics(train_band_sums[name], train_band_counts[name], device)
            for name in train_band_sums
        }
        base_qp_histogram = reduce_histogram(base_qp_histogram, device)
        effective_qp_histogram = reduce_histogram(effective_qp_histogram, device)
        cumulative_base_qp_histogram = [
            old + new for old, new in zip(cumulative_base_qp_histogram, base_qp_histogram)
        ]
        cumulative_effective_qp_histogram = [
            old + new
            for old, new in zip(cumulative_effective_qp_histogram, effective_qp_histogram)
        ]
        band_probabilities = []
        sampled_total = max(sum(base_qp_histogram), 1)
        mean_base_qp = sum(qp * n for qp, n in enumerate(base_qp_histogram)) / sampled_total
        effective_total = max(sum(effective_qp_histogram), 1)
        mean_effective_qp = (
            sum(qp * n for qp, n in enumerate(effective_qp_histogram)) / effective_total
        )
        mean_lambda = (
            sum(lambda_for_qp(qp, args) * n for qp, n in enumerate(base_qp_histogram))
            / sampled_total
        )
        if args.qp_sampling == 'three_band':
            band_probabilities = [
                {
                    'range': [low, high],
                    'expected': probability,
                    'observed': sum(base_qp_histogram[low:high + 1]) / sampled_total,
                }
                for low, high, probability in THREE_BAND_SAMPLING
            ]
        train_by_qp = {}
        for qp in val_qps:
            train_by_qp[str(qp)] = reduce_metrics(
                train_qp_sums[qp], train_qp_counts[qp], device
            )
            train_by_qp[str(qp)]['base_qp'] = qp
            train_by_qp[str(qp)]['lambda'] = lambda_for_qp(qp, args)
        val_m, val_by_qp = validate_qp_grid(
            system, i_net, teacher, val_loader, device, args, val_qps
        )

        epoch_complete = (epoch_steps == len(train_loader))
        epoch_elapsed = time.time() - epoch_start_time
        local_rng_state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all(),
        }
        rng_states_by_rank = [None] * world if is_main() else None
        dist.gather_object(local_rng_state, rng_states_by_rank, dst=0)

        if is_main():
            improved = val_m['loss'] < best_val - args.early_stopping_min_delta
            if improved:
                best_val = val_m['loss']
                bad_epochs = 0
            else:
                bad_epochs += 1
            should_stop = (
                epoch_complete
                and args.early_stopping_patience > 0
                and bad_epochs >= args.early_stopping_patience
            )

            rec = {
                'epoch': epoch,
                'epoch_number': epoch + 1,
                'epoch_complete': epoch_complete,
                'global_step': global_step,
                'steps_this_epoch': epoch_steps,
                'expected_steps_full_epoch': len(train_loader),
                'optimizer_step': optimizer_step,
                'optimizer_updates_this_epoch': epoch_optimizer_steps,
                'gradient_norm_mean': gradient_norm_sum / max(epoch_optimizer_steps, 1),
                'learning_rates': [group['lr'] for group in optimizer.param_groups],
                'samples_seen_global_this_epoch': epoch_steps * args.batch_per_gpu * world,
                'lambda_range': [args.lambda_min, args.lambda_max],
                'lambda_mapping': 'lambda(q)=lambda_min*(lambda_max/lambda_min)**((q-qp_min)/(qp_max-qp_min))',
                'qp_sampling': sampling_config(args),
                'qp_offsets': list(QP_OFFSETS),
                'distortion_weights': list(DISTORTION_WEIGHTS),
                'base_qp_histogram': base_qp_histogram,
                'effective_qp_histogram': effective_qp_histogram,
                'cumulative_base_qp_histogram': cumulative_base_qp_histogram,
                'cumulative_effective_qp_histogram': cumulative_effective_qp_histogram,
                'lambda_histogram': [
                    {
                        'base_qp': qp,
                        'lambda': lambda_for_qp(qp, args),
                        'sample_count': base_qp_histogram[qp],
                    }
                    for qp in range(args.qp_min, args.qp_max + 1)
                ],
                'observed_band_probabilities': band_probabilities,
                'mean_base_qp': mean_base_qp,
                'mean_effective_qp': mean_effective_qp,
                'mean_lambda': mean_lambda,
                'elapsed_sec': epoch_elapsed,
                'best_val_loss': best_val,
                'early_stopping_bad_epochs': bad_epochs,
                'early_stopping_patience': args.early_stopping_patience,
                'early_stopped': should_stop,
                'train': train_m,
                'val': val_m,
                'train_by_qp': train_by_qp,
                'train_by_band': train_by_band,
                'val_by_qp': val_by_qp,
                'validation_protocol': {
                    'type': 'full_validation_set_per_fixed_qp',
                    'qps': val_qps,
                    'configured_max_samples_per_qp': args.max_val_samples,
                    'actual_dataset_samples_per_qp': len(val_ds),
                },
            }

            with open(history_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')

            flat = {
                'lambda_range': [args.lambda_min, args.lambda_max],
                'lambda_mapping': 'lambda(q)=lambda_min*(lambda_max/lambda_min)**((q-qp_min)/(qp_max-qp_min))',
                'qp_sampling': sampling_config(args),
                'qp_offsets': list(QP_OFFSETS),
                'distortion_weights': list(DISTORTION_WEIGHTS),
                'epoch': epoch,
                'epoch_number': epoch + 1,
                'epoch_complete': epoch_complete,
                'global_step': global_step,
                'steps_this_epoch': epoch_steps,
                'expected_steps_full_epoch': len(train_loader),
                'optimizer_step': optimizer_step,
                'optimizer_updates_this_epoch': epoch_optimizer_steps,
                'samples_seen_global_this_epoch': epoch_steps * args.batch_per_gpu * world,
                'elapsed_sec': epoch_elapsed,
                'best_val_loss': best_val,
                'early_stopping_bad_epochs': bad_epochs,
                'early_stopped': should_stop,
                'train_loss': train_m['loss'],
                'train_bpp': train_m['bpp'],
                'train_feature_mse': train_m['feature_mse'],
                'train_psnr': train_m['psnr'],
                'val_loss': val_m['loss'],
                'val_bpp': val_m['bpp'],
                'val_feature_mse': val_m['feature_mse'],
                'val_psnr': val_m['psnr'],
            }
            csv_exists = history_csv_path.exists() and history_csv_path.stat().st_size > 0
            with open(history_csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
                if not csv_exists:
                    writer.writeheader()
                writer.writerow(flat)

            epoch_json = epoch_metrics_dir / f'epoch_{epoch + 1:02d}.json'
            epoch_json.write_text(json.dumps(rec, indent=2), encoding='utf-8')
            epoch_plot = epoch_plots_dir / f'epoch_{epoch + 1:02d}_loss_bpp_feature_mse.png'
            save_epoch_plot(history_path, epoch_plot)
            qp_plot = epoch_plots_dir / f'epoch_{epoch + 1:02d}_fixed_qp_diagnostics.png'
            save_qp_diagnostics(
                epoch + 1, train_by_qp, val_by_qp,
                qp_diagnostics_csv_path, qp_plot,
            )

            if experiment is not None:
                experiment.log_metrics({
                    'train/loss': train_m['loss'],
                    'train/bpp': train_m['bpp'],
                    'train/feature_mse': train_m['feature_mse'],
                    'train/lambda_distortion': train_m['lambda_distortion'],
                    'train/lambda_distortion_over_rate': train_m['lambda_distortion_over_rate'],
                    'train/psnr': train_m['psnr'],
                    'val/loss': val_m['loss'],
                    'val/bpp': val_m['bpp'],
                    'val/feature_mse': val_m['feature_mse'],
                    'val/lambda_distortion': val_m['lambda_distortion'],
                    'val/lambda_distortion_over_rate': val_m['lambda_distortion_over_rate'],
                    'val/psnr': val_m['psnr'],
                    'early_stopping/best_val_loss': best_val,
                    'early_stopping/bad_epochs': bad_epochs,
                }, step=epoch + 1)
                for qp in val_qps:
                    for scope, values in (('train_qp', train_by_qp), ('val_qp', val_by_qp)):
                        metrics = values[str(qp)]
                        experiment.log_metrics({
                            f'{scope}/{qp}/bpp': metrics['bpp'],
                            f'{scope}/{qp}/feature_mse': metrics['feature_mse'],
                            f'{scope}/{qp}/lambda_distortion': metrics['lambda_distortion'],
                            f'{scope}/{qp}/lambda_distortion_over_rate': metrics['lambda_distortion_over_rate'],
                        }, step=epoch + 1)
                experiment.log_image(
                    image_data=str(epoch_plot),
                    name='training_curves.png',
                    step=epoch + 1,
                )

            print('EPOCH SUMMARY:', json.dumps(rec), flush=True)
            print('SAVED EPOCH METRICS:', epoch_json, flush=True)
            print('SAVED EPOCH PLOT:', epoch_plot, flush=True)
            print('SAVED FIXED-QP DIAGNOSTICS:', qp_plot, flush=True)

            core = system.module
            obj = {
                'p_net': core.p_net.state_dict(),
                'student_front': core.student_front.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': None,
                'scaler': scaler.state_dict(),
                'rng_state': rng_states_by_rank[0],
                'rng_states_by_rank': rng_states_by_rank,
                'epoch': epoch,
                'epoch_complete': epoch_complete,
                'global_step': global_step,
                'optimizer_step': optimizer_step,
                'best_val': best_val,
                'bad_epochs': bad_epochs,
                'early_stopped': should_stop,
                'schema_version': 9,
                'lambda_task': None,
                'trainable_components': ['dcvc_rt_dmc', 'yolo_cloned_frontend'],
                'frozen_components': ['dmci', 'yolo_teacher', 'yolo_backend'],
                'feature_objective': {
                    'task_model': 'yolov5s',
                    'cloned_frontend_last_layer': 4,
                    'layer_indices': [4],
                },
                'hierarchical_qp': True,
                'hierarchical_qp_offsets': list(QP_OFFSETS),
                'hierarchical_distortion_weights': list(DISTORTION_WEIGHTS),
                'lambda_range': [args.lambda_min, args.lambda_max],
                'lambda_mapping': 'lambda(q)=lambda_min*(lambda_max/lambda_min)**((q-qp_min)/(qp_max-qp_min))',
                'qp_sampling': sampling_config(args),
                'sampling_config': sampling_config(args),
                'qp_offsets': list(QP_OFFSETS),
                'distortion_weights': list(DISTORTION_WEIGHTS),
                'base_qp_histogram': base_qp_histogram,
                'effective_qp_histogram': effective_qp_histogram,
                'cumulative_base_qp_histogram': cumulative_base_qp_histogram,
                'cumulative_effective_qp_histogram': cumulative_effective_qp_histogram,
                'observed_band_probabilities': band_probabilities,
                'mean_base_qp': mean_base_qp,
                'mean_effective_qp': mean_effective_qp,
                'mean_lambda': mean_lambda,
                'validation_protocol': {
                    'type': 'full_validation_set_per_fixed_qp',
                    'qps': val_qps,
                    'configured_max_samples_per_qp': args.max_val_samples,
                    'actual_dataset_samples_per_qp': len(val_ds),
                },
                'args': vars(args),
            }
            torch.save(obj, out_dir/'last.pth.tar')
            if epoch_complete and args.save_every and (epoch + 1) % args.save_every == 0:
                snapshot = checkpoints_dir / f'epoch_{epoch + 1:02d}.pth.tar'
                torch.save(obj, snapshot)
                print('Saved epoch snapshot:', snapshot, flush=True)
            if improved:
                torch.save(obj, out_dir/'best.pth.tar')
                print('Saved new best:', best_val, flush=True)
            if should_stop:
                print(
                    f'EARLY STOP: val loss did not improve by '
                    f'{args.early_stopping_min_delta:g} for '
                    f'{args.early_stopping_patience} epochs.',
                    flush=True,
                )

        stop_flag = torch.tensor(
            1 if is_main() and should_stop else 0,
            device=device,
            dtype=torch.int32,
        )
        dist.broadcast(stop_flag, 0)
        dist.barrier()
        if stop_flag.item() or (args.max_steps and global_step >= args.max_steps):
            break

    if experiment is not None:
        experiment.end()
    cleanup()


if __name__ == '__main__':
    main()
