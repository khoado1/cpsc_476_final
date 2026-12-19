mkdir -p p3_asr
cd p3_asr

python3 -m venv .venv
source .venv/bin/activate

pip install vosk==0.3.42 sounddevice

curl -L https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip -o model.zip
unzip model.zip

# Check the microphone
python DoKhoaProb3Mic.py --list-devices

python DoKhoaProb3Mic.py