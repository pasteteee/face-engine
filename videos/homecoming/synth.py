import sys,os,io,wave,numpy as np,soundfile as sf
M='/mnt/project-files/tools/tts/models'; lang=sys.argv[1]; out=sys.argv[2]; os.makedirs(out,exist_ok=True)
if lang=='en':
    from kokoro_onnx import Kokoro
    k=Kokoro(f'{M}/kokoro-v1.0.onnx',f'{M}/voices-v1.0.bin')
    def say(t): a,sr=k.create(t,voice='am_michael',speed=1.0,lang='en-us'); return a,sr
else:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    v=PiperVoice.load(f'{M}/ru_RU-dmitri-medium.onnx')
    def say(t):
        b=io.BytesIO()
        with wave.open(b,'wb') as w: v.synthesize_wav(t,w,syn_config=SynthesisConfig(length_scale=0.95,noise_scale=0.7,noise_w_scale=0.9))
        b.seek(0); a,sr=sf.read(b,dtype='float32'); return a,sr
ONLY=set(sys.argv[3:])
for line in open(f"lines_{lang}.txt",encoding="utf-8"):
    i,t=line.strip().split("|",1)
    if ONLY and i not in ONLY: continue
    a,sr=say(t); a=a/max(1e-6,abs(a).max())*0.9
    sf.write(f'{out}/{i}.wav',a,sr); print(i,round(len(a)/sr,2))
