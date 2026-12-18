mkdir -p p1_yolo
cd p1_yolo

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -U ultralytics

# Verify MPS

python -c "import torch; print('MPS:', torch.backends.mps.is_available())"

# Download the test image

curl -L https://ultralytics.com/images/bus.jpg -o bus.jpg

PYTORCH_ENABLE_MPS_FALLBACK=1 \
python DoKhoaProb1Train.py

python DoKhoaProb1Inference_bus.py

open bus_detected.jpg
