#!/usr/bin/python 
# -*- coding: utf-8 -*-
import argparse
import logging
import math
import os
import random
import time
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import yaml
from torch.cuda import amp
from tqdm import tqdm
import torch.nn.functional as F  # ADD THIS LINE

import test
from models.SRyolo import Model
from utils.general import labels_to_class_weights, increment_path, init_seeds, \
    fitness, strip_optimizer, check_file, set_logging, one_cycle, colorstr
from utils.loss import ComputeLoss
from utils.plots import plot_results
from utils.torch_utils import ModelEMA, select_device
from utils.datasets_numpy import create_numpy_dataloader  # New dataloader for numpy arrays

logger = logging.getLogger(__name__)

def train(hyp, opt, device):
    logger.info(colorstr('hyperparameters: ') + ', '.join(f'{k}={v}' for k, v in hyp.items()))
    save_dir = Path(opt.save_dir)
    
    # Directories
    wdir = save_dir / 'weights'
    wdir.mkdir(parents=True, exist_ok=True)
    last = wdir / 'last.pt'
    best = wdir / 'best.pt'
    results_file = save_dir / 'results.txt'
    print(f"Results will be saved to: {results_file}")
    # Save settings
    with open(save_dir / 'hyp.yaml', 'w') as f:
        yaml.dump(hyp, f, sort_keys=False)
    with open(save_dir / 'opt.yaml', 'w') as f:
        yaml.dump(vars(opt), f, sort_keys=False)

    # Configure - FIX THE ERROR HERE:
    plots = not getattr(opt, 'evolve', False)  # Safe access to evolve attribute
    with open(opt.data) as f:
        data_dict = yaml.load(f, Loader=yaml.SafeLoader)

    nc = 1 if opt.single_cls else int(data_dict['nc'])
    names = ['item'] if opt.single_cls and len(data_dict['names']) != 1 else data_dict['names']
    assert len(names) == nc, '%g names found for nc=%g dataset in %s' % (len(names), nc, opt.data)

    # Model
    pretrained = opt.weights.endswith('.pt')
    down_factor = int(opt.train_img_size / opt.test_img_size)
    
    if pretrained:
        ckpt = torch.load(opt.weights, map_location=device)
        model = Model(opt.cfg or ckpt['model'].yaml, input_mode=opt.input_mode, ch_steam=opt.ch_steam, 
                     ch=opt.ch, nc=nc, anchors=hyp.get('anchors'), sr=opt.super, factor=down_factor).to(device)
        exclude = ['anchor'] if (opt.cfg or hyp.get('anchors')) and not opt.resume else []
        state_dict = ckpt['model'].float().state_dict()
        state_dict = {k: v for k, v in state_dict.items() if k in model.state_dict() and not any(x in k for x in exclude)}
        model.load_state_dict(state_dict, strict=False)
        logger.info('Transferred %g/%g items from %s' % (len(state_dict), len(model.state_dict()), opt.weights))
    else:
        model = Model(opt.cfg, input_mode=opt.input_mode, ch_steam=opt.ch_steam, ch=opt.ch, 
                     nc=nc, anchors=hyp.get('anchors'), sr=opt.super, factor=down_factor).to(device)

    train_path = data_dict['train']
    test_path = data_dict['val']

    # Optimizer
    nbs = 64  # nominal batch size
    accumulate = max(round(nbs / opt.batch_size), 1)
    hyp['weight_decay'] *= opt.batch_size * accumulate / nbs

    pg0 = []
    for k, v in model.named_parameters():
        if v.requires_grad:
            pg0.append(v)

    if opt.adam:
        optimizer = optim.Adam(pg0, lr=hyp['lr0'], betas=(hyp['momentum'], 0.999))
    else:
        optimizer = optim.SGD(pg0, lr=hyp['lr0'], momentum=hyp['momentum'], nesterov=True)

    # Scheduler
    if opt.linear_lr:
        lf = lambda x: (1 - x / (opt.epochs - 1)) * (1.0 - hyp['lrf']) + hyp['lrf']
    else:
        lf = one_cycle(1, hyp['lrf'], opt.epochs)
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    # EMA
    ema = ModelEMA(model)

    # Resume
    start_epoch, best_fitness = 0, 0.0
    if pretrained and opt.resume:
        if ckpt['optimizer'] is not None:
            optimizer.load_state_dict(ckpt['optimizer'])
            best_fitness = ckpt['best_fitness']
        if ckpt.get('ema'):
            ema.ema.load_state_dict(ckpt['ema'].float().state_dict())
            ema.updates = ckpt['updates']
        start_epoch = ckpt['epoch'] + 1

    # Image sizes
    gs = max(int(model.stride.max()), 32)
    nl = model.model[-1].nl
    imgsz, imgsz_test = [opt.train_img_size, opt.test_img_size]

    # Trainloader with NUMPY ARRAYS
    dataloader, dataset = create_numpy_dataloader(
        train_path, imgsz, opt.batch_size, gs, opt,
        hyp=hyp, augment=False, cache=opt.cache_images, rect=opt.rect,
        workers=opt.workers, prefix=colorstr('train: ')
    )

    all_labels = []
    for label in dataset.labels:
        if label.size > 0 and label.ndim == 2:  # Only add non-empty 2D arrays
            all_labels.append(label)
        
    if all_labels:
        mlc = np.concatenate(all_labels, 0)[:, 0].max()
    else:
        mlc = 0  # No labels found
        print("WARNING: No labels found in dataset")
    nb = len(dataloader)
    assert mlc < nc, 'Label class %g exceeds nc=%g in %s' % (mlc, nc, opt.data)

    # Testloader with NUMPY ARRAYS
    testloader = create_numpy_dataloader(
        test_path, imgsz_test, opt.batch_size * 2, gs, opt,
        hyp=hyp, cache=opt.cache_images and not opt.notest, rect=False,
        workers=opt.workers, pad=0.5, prefix=colorstr('val: ')
    )[0]

    # Model parameters
    hyp['box'] *= 3. / nl
    hyp['cls'] *= nc / 80. * 3. / nl
    hyp['obj'] *= (imgsz / 640) ** 2 * 3. / nl
    model.nc = nc
    model.hyp = hyp
    model.gr = 1.0
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc
    model.names = names

    # Start training
    t0 = time.time()
    nw = max(round(hyp['warmup_epochs'] * nb), 1000)
    maps = np.zeros(nc)
    results = (0, 0, 0, 0, 0, 0, 0)
    scheduler.last_epoch = start_epoch - 1
    scaler = amp.GradScaler(enabled=device.type != 'cpu')
    compute_loss = ComputeLoss(model)

    logger.info(f'Image sizes {imgsz} train, {imgsz_test} test\n'
                f'Using {dataloader.num_workers} dataloader workers\n'
                f'Logging results to {save_dir}\n'
                f'Starting training for {opt.epochs} epochs...')

    for epoch in range(start_epoch, opt.epochs):
        model.train()
        mloss = torch.zeros(4, device=device)
        pbar = enumerate(dataloader)
        logger.info(('\n' + '%10s' * 8) % ('Epoch', 'gpu_mem', 'box', 'obj', 'cls', 'total', 'labels', 'img_size'))
        pbar = tqdm(pbar, total=nb)
        optimizer.zero_grad()

        for i, (imgs, irs, targets, paths, _) in pbar:
            ni = i + nb * epoch
            
            # NUMPY ARRAYS are already in [0,1] range, just move to device
            image = imgs.to(device, non_blocking=True).float()
            ir_image = irs.to(device, non_blocking=True).float()

            # Handle super-resolution downsampling if needed
            if down_factor > 1:
                imgs = F.interpolate(image, size=[i//down_factor for i in image.size()[2:]], 
                                   mode='bilinear', align_corners=True)
                irs = F.interpolate(ir_image, size=[i//down_factor for i in ir_image.size()[2:]], 
                                  mode='bilinear', align_corners=True)
            else:
                imgs = image
                irs = ir_image

            # Warmup
            if ni <= nw:
                xi = [0, nw]
                accumulate = max(1, np.interp(ni, xi, [1, nbs / opt.batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):
                    x['lr'] = np.interp(ni, xi, [hyp['warmup_bias_lr'] if j == 2 else 0.0, x['initial_lr'] * lf(epoch)])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [hyp['warmup_momentum'], hyp['momentum']])

            # Forward
            with amp.autocast(enabled=device.type != 'cpu'):
                if opt.super:
                    pred, output_sr, _ = model(imgs, irs, opt.input_mode)
                else:
                    pred, _ = model(imgs, irs, opt.input_mode)
                    
                loss, lbox, lobj, lcls = compute_loss(pred, targets.to(device))
                loss_items = torch.cat((lbox, lobj, lcls, loss)).detach()
                
                if opt.super:
                    if opt.input_mode == 'IR':
                        sr_loss = 0.1 * torch.nn.L1Loss()(output_sr, ir_image)
                    elif opt.input_mode == 'RGB':
                        sr_loss = 0.1 * torch.nn.L1Loss()(output_sr, image)
                    else:
                        sr_loss = 0.1 * (torch.nn.L1Loss()(output_sr[:, 0:3, :, :], image) + 
                                       torch.nn.L1Loss()(output_sr[:, 3:, :, :], ir_image[:, 0:1, :, :]))
                    loss += sr_loss

            # Backward
            scaler.scale(loss).backward()

            # Optimize
            if ni % accumulate == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)

            # Print
            mloss = (mloss * i + loss_items) / (i + 1)
            mem = '%.3gG' % (torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0)
            s = ('%10s' * 2 + '%10.4g' * 6) % (
                '%g/%g' % (epoch, opt.epochs - 1), mem, *mloss, targets.shape[0], imgs.shape[-1])
            pbar.set_description(s)

        # Scheduler
        lr = [x['lr'] for x in optimizer.param_groups]
        scheduler.step()

        # Validation
        ema.update_attr(model, include=['yaml', 'nc', 'hyp', 'gr', 'names', 'stride', 'class_weights'])
        final_epoch = epoch + 1 == opt.epochs
        
        if not opt.notest or final_epoch:
            results, maps, times = test.test(
                data_dict,
                batch_size=opt.batch_size * 2,
                imgsz=imgsz_test,
                input_mode=opt.input_mode,
                model=ema.ema,
                single_cls=opt.single_cls,
                dataloader=testloader,
                save_dir=save_dir,
                verbose=nc < 50 and final_epoch,
                plots=plots and final_epoch,
                compute_loss=compute_loss,
                save_json=opt.save_json
            )

        # Save results
        with open(results_file, 'a') as f:
            f.write(s + '%10.4g' * 7 % results + '\n')

        # Update best mAP
        fi = fitness(np.array(results).reshape(1, -1))
        if fi > best_fitness:
            best_fitness = fi

        # Save model
        if not opt.nosave or (final_epoch and not opt.evolve):
            ckpt = {
                'epoch': epoch,
                'best_fitness': best_fitness,
                'training_results': results_file.read_text(),
                'model': deepcopy(model).half(),
                'ema': deepcopy(ema.ema).half(),
                'updates': ema.updates,
                'optimizer': optimizer.state_dict(),
            }

            torch.save(ckpt, last)
            if best_fitness == fi:
                torch.save(ckpt, best)

    # End training
    logger.info('%g epochs completed in %.3f hours.\n' % (opt.epochs - start_epoch, (time.time() - t0) / 3600))
    
    if plots:
        plot_results(save_dir=save_dir)
    
    # Strip optimizers
    for f in [last, best]:
        if f.exists():
            strip_optimizer(f)
    
    torch.cuda.empty_cache()
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Essential arguments only
    parser.add_argument('--weights', type=str, default='', help='initial weights path')
    parser.add_argument('--cfg', type=str, default='models/SRyolo_MF.yaml', help='model.yaml path')
    parser.add_argument('--super', action='store_true', help='super resolution')
    parser.add_argument('--data', type=str, default='data/SRvedai.yaml', help='data.yaml path')
    parser.add_argument('--hyp', type=str, default='data/hyp.scratch.yaml', help='hyperparameters path')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--ch_steam', type=int, default=3)
    parser.add_argument('--ch', type=int, default=64)
    parser.add_argument('--rect', action='store_true', help='rectangular training')
    parser.add_argument('--input_mode', type=str, default='RGB+IR+MF', help='RGB IR RGB+IR RGB+IR+MF')
    parser.add_argument('--batch-size', type=int, default=2, help='total batch size')
    parser.add_argument('--train_img_size', type=int, default=1024, help='train image size')
    parser.add_argument('--test_img_size', type=int, default=512, help='test image size')
    parser.add_argument('--device', default='0', help='cuda device')
    parser.add_argument('--workers', type=int, default=4, help='number of workers')
    parser.add_argument('--project', default='runs/train', help='save to project/name')
    parser.add_argument('--name', default='exp', help='save to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok')
    parser.add_argument('--cache-images', action='store_true', help='cache numpy arrays for faster training')
    parser.add_argument('--resume', action='store_true', help='resume training')
    parser.add_argument('--adam', action='store_true', help='use Adam optimizer')
    parser.add_argument('--linear-lr', action='store_true', help='linear LR')
    parser.add_argument('--save-json', action='store_true', help='save coco predictions')
    parser.add_argument('--single-cls', action='store_true', help='train multi-class data as single-class')
    parser.add_argument('--notest', action='store_true', help='only test final epoch')
    parser.add_argument('--evolve', action='store_true', help='evolve hyperparameters')
    parser.add_argument('--nosave', action='store_true', help='only save final checkpoint')

    opt = parser.parse_args()

    set_logging()
    opt.img_size = [opt.train_img_size, opt.test_img_size]
    opt.save_dir = increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok)
    
    # Hyperparameters
    with open(opt.hyp, encoding='utf-8') as f:
        hyp = yaml.load(f, Loader=yaml.SafeLoader)

    device = select_device(opt.device, batch_size=opt.batch_size)
    
    train(hyp, opt, device)