mkdir -p p2_cifar10
cd p2_cifar10

python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision matplotlib

python3 DoKhoaProb2.py --download-only

