import base64
import librosa
import numpy as np
from pydub import AudioSegment
from io import BytesIO


TARGET_SR = 16000
N_MFCC = 13


def _normalize(samples: np.ndarray) -> np.ndarray:
    samples = samples.astype(np.float32)
    peak = np.max(np.abs(samples)) + 1e-6
    return samples / peak


def _extract_features_from_samples(samples: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    samples = _normalize(samples)

    mfcc = librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    zcr = np.mean(librosa.feature.zero_crossing_rate(samples))
    rms = np.mean(librosa.feature.rms(y=samples))

    features = np.concatenate([
        mfcc_mean,   # 13
        mfcc_std,    # 13
        [zcr],       # 1
        [rms]        # 1
    ])

    return features  # TOTAL = 28


def _load_audio(source) -> np.ndarray:
    audio = AudioSegment.from_mp3(source)
    audio = audio.set_frame_rate(TARGET_SR).set_channels(1)
    return np.array(audio.get_array_of_samples())


def extract_features_from_mp3(mp3_path: str) -> np.ndarray:
    samples = _load_audio(mp3_path)
    return _extract_features_from_samples(samples)


def extract_features_from_base64(base64_audio: str) -> np.ndarray:
    audio_bytes = base64.b64decode(base64_audio)
    samples = _load_audio(BytesIO(audio_bytes))
    return _extract_features_from_samples(samples)
