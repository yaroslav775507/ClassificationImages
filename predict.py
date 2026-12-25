"""Прогноз по PNG с сохранёнными весами без повторного обучения."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import googlenet

SIZE = 80
def prepare(im):
    gray = im.convert('L')
    pixels = np.asarray(gray, dtype=np.float32)
    bg = int(np.median(pixels))
    adjusted = Image.fromarray(np.clip(bg + 1.12*(pixels-bg),0,255).round().astype('uint8'))
    return ImageOps.pad(adjusted, (SIZE,SIZE), method=Image.Resampling.LANCZOS, color=bg)

mean = torch.tensor([.485,.456,.406])[None,:,None,None]
std = torch.tensor([.229,.224,.225])[None,:,None,None]

def normalize(x):
    return ((x[:,None]-mean)/std).contiguous(memory_format=torch.channels_last)

class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),
                                    nn.GroupNorm(4,c), nn.ReLU(),
                                    nn.Conv2d(c,c,3,padding=1,bias=False),nn.GroupNorm(4,c))
    def forward(self,x):
        return torch.relu(x + self.branch(x))

def scratch():
    layers, channels = [], 3
    for c in (12,24,48):
        layers.extend([nn.Conv2d(channels,c,3,stride=2,padding=1,bias=False),
                       nn.GroupNorm(4,c),nn.ReLU(),Residual(c)])
        channels = c
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(48,3))


def load_model(weights):
    ckpt = torch.load(weights, map_location='cpu', weights_only=True)
    if ckpt['size'] != SIZE:
        raise ValueError('Размер изображения не соответствует сохранённым весам')
    if ckpt['mode'] == 'cnn':
        model = scratch()
    else:
        model = googlenet(weights=None, aux_logits=False, init_weights=False,
                          transform_input=True, num_classes=len(ckpt['classes']))
        model.dropout = nn.Identity()
    model.load_state_dict(ckpt['weights'])
    return model.eval(), ckpt['classes']


@torch.inference_mode()
def classify(path, model, labels):
    with Image.open(path) as im:
        x = torch.from_numpy(np.array(prepare(im))).float()[None] / 255
    probabilities = model(normalize(x)).softmax(1)[0].tolist()
    return dict(zip(labels, probabilities))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, nargs='+')
    parser.add_argument('--weights', type=Path, default=Path(__file__).parent/'results'/'best.pt')
    args = parser.parse_args()
    net, labels = load_model(args.weights)
    for path in args.images:
        scores = classify(path, net, labels)
        print(path.name, '→', max(scores, key=scores.get))
        print('  '.join(f'{name} {value:.3%}' for name, value in scores.items()))
