"""Check the installed speech runtime against the original 4-second H3 track."""
from pathlib import Path
import numpy as np
import torch
import av
import wave
from engine import OUT
import voice


def test():
    with av.open(str(OUT / "Qingzhou/H3_00002_.mp4")) as f:
        sr=f.streams.audio[0].rate
        samples=np.concatenate([a.to_ndarray() for a in f.decode(audio=0)],axis=-1)[:,:sr*4]
    ambience={"waveform":torch.from_numpy(samples).unsqueeze(0),"sample_rate":sr}
    node=voice.QingzhouSovitsMix()
    assert node.mix(ambience,"",1,-34)[0] is ambience
    mixed,solo=node.mix(ambience,voice.LINE,1.0,-34)
    for name,signal in [("mix",mixed),("voice",solo)]:
        x=signal["waveform"][0].numpy()
        assert x.shape==(2,sr*4) and np.max(abs(x))<.9
        print(name,"dBFS",20*np.log10(np.sqrt(np.mean(x**2))),"peak",np.max(abs(x)))
        with wave.open(str(OUT / (name+".wav")),"wb") as f:
            f.setnchannels(2)
            f.setframerate(sr)
            f.setsampwidth(2)
            f.writeframes((x.T*32767).astype("<i2").tobytes())


if __name__=="__main__":
    test()
