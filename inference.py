'''Run inference with a trained CIFAR10 ResNet-18 on CPU (e.g. Raspberry Pi 4).

Usage:
    python inference.py                      # accuracy on the CIFAR10 test set + timing
    python inference.py --image cat.jpg      # classify a single image
    python inference.py --ckpt path/to/ckpt.pth --threads 4
'''


