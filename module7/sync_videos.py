import subprocess
import numpy as np
import imageio_ffmpeg
from scipy.io import wavfile
from scipy.signal import correlate

SR = 16000


def extract_audio(video, out_wav):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [exe, "-y", "-i", video, "-vn", "-ac", "1", "-ar", str(SR), "-f", "wav", out_wav],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    rate, data = wavfile.read(out_wav)
    return rate, data.astype(np.float32)


def normalize(x):
    return (x - x.mean()) / (x.std() + 1e-9)


rate_l, audio_l = extract_audio("room_left.mp4", "left_audio.wav")
rate_r, audio_r = extract_audio("room_right.mp4", "right_audio.wav")

a = normalize(audio_l)
b = normalize(audio_r)

corr = correlate(b, a, mode="full", method="fft")
lag = np.argmax(corr) - (len(a) - 1)
offset = lag / rate_l

print(f"Left audio length:  {len(a) / rate_l:.2f} s")
print(f"Right audio length: {len(b) / rate_r:.2f} s")
print(f"Offset (right relative to left): {offset:.3f} s")