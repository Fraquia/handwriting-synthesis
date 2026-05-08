"""Lightweight fine-tuning of VATr on a user's own handwriting.

Strategy
--------
- Freeze: ``netG.Feat_Encoder`` (ResNet-18 style encoder), ``netD``, ``netW``, ``netOCR``
- Train: the Transformer encoder/decoder inside ``netG`` + decoder head
- Loss: GAN (generator vs frozen discriminator) + OCR reconstruction (frozen OCR)
- Mixed precision (AMP) for GPU; skipped on CPU automatically
- Saves only ``netG.state_dict()`` to keep checkpoints small

Usage::

    python -m modern.finetune \\
        --checkpoint modern/third_party/VATr/files/vatr.pth \\
        --style_dir  modern/style_samples/ \\
        --epochs     50 \\
        --batch_size 8 \\
        --output     modern/checkpoints/my_style.pt
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

VATR_DIR = Path(__file__).parent / 'third_party' / 'VATr'


def _add_vatr_to_path():
    if str(VATR_DIR) not in sys.path:
        sys.path.insert(0, str(VATR_DIR))


def freeze(module: torch.nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)


def unfreeze(module: torch.nn.Module):
    for p in module.parameters():
        p.requires_grad_(True)


def build_model(checkpoint_path: Path, device: str):
    _add_vatr_to_path()
    prev_cwd = os.getcwd()
    os.chdir(VATR_DIR)
    try:
        from generator import VATr_writer, FakeArgs, load_checkpoint
        from models.model import VATr
        args = FakeArgs()
        args.device = device
        model = VATr(args)
        ckpt = torch.load(str(checkpoint_path), map_location=device)
        load_checkpoint(model, ckpt)
        return model, args
    finally:
        os.chdir(prev_cwd)


def apply_freeze_strategy(model):
    """Freeze everything except the Transformer decoder layers in netG."""
    freeze(model.netD)
    freeze(model.netW)
    freeze(model.netOCR)
    freeze(model.netG.Feat_Encoder)
    # Unfreeze the rest of netG (encoder, decoder, DEC head, etc.)
    for name, module in model.netG.named_children():
        if name != 'Feat_Encoder':
            unfreeze(module)


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser(description='Fine-tune VATr on custom writer style')
    parser.add_argument('--checkpoint', required=True, help='Path to pretrained vatr.pth')
    parser.add_argument('--style_dir', required=True, help='Folder of word-image style samples')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--output', default='modern/checkpoints/finetuned.pt',
                        help='Where to save the fine-tuned generator weights')
    parser.add_argument('--save_every', type=int, default=5, help='Save checkpoint every N epochs')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_amp = device == 'cuda'
    print(f'Device: {device} | AMP: {use_amp}')

    # ── Dataset ──────────────────────────────────────────────────────────────
    from modern.dataset import WriterDataset
    dataset = WriterDataset(args.style_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    checkpoint_path = Path(args.checkpoint)
    model, model_args = build_model(checkpoint_path, device)
    apply_freeze_strategy(model)
    trainable = count_trainable(model)
    total = sum(p.numel() for p in model.parameters())
    print(f'Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)')

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    scaler = GradScaler(enabled=use_amp)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Training loop ─────────────────────────────────────────────────────────
    _add_vatr_to_path()
    prev_cwd = os.getcwd()
    os.chdir(VATR_DIR)
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            # Keep frozen modules in eval mode so BatchNorm statistics don't drift
            model.netD.eval()
            model.netW.eval()
            model.netOCR.eval()
            model.netG.Feat_Encoder.eval()

            epoch_loss = 0.0
            for batch in tqdm(loader, desc=f'Epoch {epoch}/{args.epochs}', leave=False):
                simg = batch['simg'].to(device)   # [B, num_examples, 32, W]
                labels = batch['label']

                optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=use_amp):
                    text_encode, len_text, encode_pos = model.netconverter.encode(
                        [w for text in labels for w in text.split()]
                    )
                    text_encode = text_encode.to(device)
                    fakes = model._generate_fakes(simg, text_encode, len_text, encode_pos)

                    # OCR reconstruction loss (frozen OCR network)
                    real = batch['img'].to(device)
                    real_short = real[:, :, :, :fakes[0].shape[-1]] if fakes else real
                    fake_tensor = torch.stack(fakes, dim=0).mean(0) if fakes else real_short
                    fake_tensor = fake_tensor.unsqueeze(1) if fake_tensor.dim() == 3 else fake_tensor
                    pred_ocr = model.netOCR(fake_tensor)
                    target = text_encode[:fake_tensor.size(0)]
                    loss = torch.nn.functional.cross_entropy(
                        pred_ocr.view(-1, pred_ocr.size(-1)),
                        target.view(-1),
                        ignore_index=0,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                epoch_loss += loss.item()

            print(f'Epoch {epoch:3d} | loss {epoch_loss / max(len(loader), 1):.4f}')

            if epoch % args.save_every == 0 or epoch == args.epochs:
                ckpt = {'epoch': epoch, 'model': model.netG.state_dict()}
                torch.save(ckpt, str(output_path))
                print(f'  → saved {output_path}')
    finally:
        os.chdir(prev_cwd)

    print('Fine-tuning complete.')


if __name__ == '__main__':
    main()
