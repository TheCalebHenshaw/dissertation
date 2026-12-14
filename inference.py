'''Run inference with a trained CIFAR10 ResNet-18 on CPU (e.g. Raspberry Pi 4).

Usage:
    python inference.py                      # accuracy on the CIFAR10 test set + timing
    python inference.py --image cat.jpg      # classify a single image
    python inference.py --images ./images/          # classify all images in a folder
    python inference.py --ckpt path/to/ckpt.pth --threads 4
'''
import argparse
import time
import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def build_model():
    # Must match the architecture used in training exactly.
    net = resnet18(weights=None, num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


def load_model(ckpt_path):
    net = build_model()
    # map_location='cpu' lets a checkpoint trained on a GPU load on the Pi.
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    net.load_state_dict(checkpoint['net'])
    net.eval()
    print(f'==> Loaded {ckpt_path} (saved at epoch {checkpoint["epoch"] + 1}, '
          f'test acc {checkpoint["acc"]:.2f}%)')
    return net


def benchmark_latency(net, runs=50, warmup=10):
    '''Single-image latency, the number that matters for real-time use.'''
    x = torch.randn(1, 3, 32, 32)
    with torch.inference_mode():
        for _ in range(warmup):
            net(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            net(x)
            times.append(time.perf_counter() - t0)
    times.sort()
    print(f'==> Batch-1 latency: median {1000 * times[len(times) // 2]:.1f} ms, '
          f'p90 {1000 * times[int(len(times) * 0.9)]:.1f} ms '
          f'({1 / times[len(times) // 2]:.1f} images/s)')


def evaluate(net, batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform)
    # Small worker count: the Pi has 4 cores and they're needed for the model.
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=1)

    correct = total = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for inputs, targets in testloader:
            outputs = net(inputs)
            correct += outputs.argmax(1).eq(targets).sum().item()
            total += targets.size(0)
    elapsed = time.perf_counter() - t0
    print(f'==> Test accuracy: {100 * correct / total:.2f}% on {total} images')
    print(f'==> Throughput (batch {batch_size}): {total / elapsed:.1f} images/s '
          f'({elapsed:.1f}s total)')


def classify_image(net, path):
    from PIL import Image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    x = transform(Image.open(path).convert('RGB')).unsqueeze(0)
    with torch.inference_mode():
        probs = net(x).softmax(1)[0]
    top = probs.topk(3)
    for p, i in zip(top.values, top.indices):
        print(f'  {CLASSES[i]:>6s}: {100 * p:.1f}%')

def classify_images(net, path):
    #detect everything in the path that is a valid image and pass it into classify_image
    for file in os.listdir(path):
        if file.endswith('.jpg') or file.endswith('.png'):
            print(f'==> Classifying {file}')
            classify_image(net, os.path.join(path, file))

def main():
    parser = argparse.ArgumentParser(description='CIFAR10 ResNet-18 inference')
    parser.add_argument('--ckpt', default='./checkpoint/ckpt.pth')
    parser.add_argument('--image', help='classify a single image instead of the test set')
    parser.add_argument('--images', help='classify all images in a folder instead of the test set')
    parser.add_argument('--batch-size', default=100, type=int)
    parser.add_argument('--threads', default=4, type=int, help='CPU threads (Pi 4 has 4 cores)')
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    net = load_model(args.ckpt)

    if args.image:
        classify_image(net, args.image)
    elif args.images:
        classify_images(net, args.images)
    else:
        benchmark_latency(net)
        evaluate(net, args.batch_size)


if __name__ == '__main__':
    main()