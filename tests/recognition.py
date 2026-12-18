"""Run a labelled local evaluation. Pass female and male SPRINGLab IndicTTS_Manipuri parquet shards."""
import sys, io, json, os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import onnxruntime as ort
from scipy.signal import resample_poly

options = ort.SessionOptions()
options.intra_op_num_threads = 2
def session(name):
    return ort.InferenceSession(os.getenv("ASR_MODEL","assets/recognizer.onnx") if name=="recognizer" else "assets/features.onnx", options, providers=['CPUExecutionProvider'])
front, model = session('features'), session('recognizer')
vocab = [line.split()[0] for line in Path('assets/vocab.txt').read_text().splitlines()]
def recognize(y):
    f, lens = front.run(None, dict(waveforms=y[None], waveforms_lens=np.array([len(y)],np.int64)))
    logits, = model.run(None, dict(audio_signal=f, length=lens))
    seq = logits[0, :(lens[0]+3)//4].argmax(axis=-1)
    ids = [i for j,i in enumerate(seq) if i not in (0,256) and (j==0 or seq[j-1]!=i)]
    return ''.join(vocab[i] for i in ids).replace('▁',' ').strip()

with open('build/recognition.jsonl','w') as out:
    for shard in sys.argv[1:]:
        rows=pq.ParquetFile(shard).read_row_group(0).to_pylist()
        for j,row in enumerate(rows):
            y,sr=sf.read(io.BytesIO(row['audio']['bytes']),dtype='float32')
            pcm=resample_poly(y,16000,sr).astype('float32')
            result=recognize(pcm)
            if j<3:
                print(row['text'],result,flush=True)
                sf.write(f"build/example{row['gender']}-{j}.wav",pcm,16000)
            print(json.dumps(dict(speaker=row['gender'],ref=row['text'],hyp=result),ensure_ascii=False),file=out,flush=True)
