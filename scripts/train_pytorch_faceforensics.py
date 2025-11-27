"""
Train wrapper that reuses FaceForensics classification network (PyTorch).

This script attempts to import the FaceForensics `network.models` and uses
`TransferModel` to fine-tune on a folder of images organized as:

    data_dir/
        real/
            img1.jpg
            img2.jpg
            ...
        fake/
            img1.jpg
            img2.jpg
            ...

If the FaceForensics repo is present (see `integrations/faceforensics_adapter.py`),
we use their `model_selection` and `xception` paths and transforms. Otherwise we
fall back to torchvision models and torchvision transforms.

NOTE: This script requires PyTorch. Install with:
    pip install torch torchvision pretrainedmodels tqdm dlib opencv-python

Usage (PowerShell):
    cd C:/Users/User/Desktop/DeepFakeDetection/deepfake-detection-main
    ./.venv/Scripts/python.exe scripts/train_pytorch_faceforensics.py --data-dir C:/path/to/data --epochs 5 --batch-size 16 --cuda

"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import time

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
except Exception:
    torch = None

# optional faceforensics imports
try:
    from integrations.faceforensics_adapter import add_faceforensics_path
    add_faceforensics_path()
    from classification.network.models import model_selection
    from classification.dataset.transform import xception_default_data_transforms
    HAS_FACEFORENSICS = True
except Exception:
    model_selection = None
    xception_default_data_transforms = None
    HAS_FACEFORENSICS = False


class SimpleImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, max_samples=None):
        self.root = Path(root_dir)
        self.samples = []
        for label, sub in enumerate(['real', 'fake']):
            d = self.root / sub
            if d.exists():
                for p in d.glob('**/*'):
                    if p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        self.samples.append((str(p), label))
        if max_samples:
            self.samples = self.samples[:max_samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label = self.samples[idx]
        img = Image.open(p).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(image_size):
    if HAS_FACEFORENSICS and xception_default_data_transforms is not None:
        # Use their test transform for consistency
        preprocess = xception_default_data_transforms['train']
        return preprocess
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])


def build_model(modelname='resnet18', num_classes=2, dropout=None, device='cpu'):
    if HAS_FACEFORENSICS and model_selection is not None and modelname == 'xception':
        model, image_size, *_ = model_selection('xception', num_out_classes=num_classes)
        # model is a TransferModel wrapper (nn.Module)
    else:
        import torchvision
        if modelname == 'resnet18':
            model = torchvision.models.resnet18(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            image_size = 224
        elif modelname == 'resnet50':
            model = torchvision.models.resnet50(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            image_size = 224
        else:
            raise ValueError('Unsupported modelname')
    model = model.to(device)
    return model, image_size


def train(args):
    if torch is None:
        raise RuntimeError('PyTorch not installed in this environment. Install torch before running.')

    device = 'cuda' if args.cuda and torch.cuda.is_available() else 'cpu'
    print('Using device:', device)

    model, image_size = build_model(args.model, num_classes=2, dropout=0.0, device=device)
    transform = get_transforms(image_size)

    dataset = SimpleImageDataset(args.data_dir, transform=transform, max_samples=args.max_samples)
    if len(dataset) == 0:
        print('No images found in', args.data_dir, 'expected subfolders: real/ and fake/')
        return

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()
        for i, (inputs, labels) in enumerate(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            if isinstance(outputs, tuple) or isinstance(outputs, list):
                outputs = outputs[0]
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if i % 10 == 0 and i > 0:
                print(f'Epoch {epoch+1}/{args.epochs} Step {i}/{len(loader)} Loss {running_loss/total:.4f} Acc {correct/total:.4f}')
        t1 = time.time()
        print(f'Epoch {epoch+1} finished in {t1-t0:.1f}s Loss {running_loss/total:.4f} Acc {correct/total:.4f}')

    # Save final model
    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, f'model_{args.model}.pth')
    torch.save(model.state_dict(), save_path)
    print('Saved model to', save_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--max-samples', type=int, default=None)
    p.add_argument('--output-dir', default='models_pytorch')
    p.add_argument('--model', default='resnet18', choices=['resnet18', 'resnet50', 'xception'])
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
