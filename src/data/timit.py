"""Exact published PCM input, without codec conversion or temporal alignment."""

import wave

import numpy as np


def read_pcm(path, rate):
    with wave.open(str(path)) as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, rate):
            raise ValueError("unexpected official WAV format")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").copy()
