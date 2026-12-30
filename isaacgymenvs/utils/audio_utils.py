import numpy as np
import torch
import torch.nn.functional as F

import librosa
from sklearn import preprocessing

def load_and_process_audio(filename: str, feat_type: str, feat_dim: int, sample_fps: int, motion_length_in_time: float) -> torch.Tensor:
    """load audio file and process it to a given feature type

    Args:
        filename (str): audio file name
        feat_type (str): audio feature type
            - rmse: magnitude of an audio signal
            - spectrogram: spectrogram of an audio signal
            - mel_spectrogram: spectrogram in mel-frequency
            - mfcc: mel frequency cepstrum coefficients
            - onset: onset strength
            - tempogram: tempogram of an audio signal
            - onset+mfcc: onset strength + mfcc concatentated feature
            - rmse+onset: rmse + onset strength concatenated feature

        feat_dim (int): audio feature dimension
        sample_fps (int): audio sampling fps, based on control frequency
        motion_length_in_time (float): length of a motion in real time (not number of frames)

    Returns:
        torch.Tensor: processed audio feature tensor
    """
    sig, sr = librosa.load(filename)
    # mp3 decoders may pad the signal by a few frames
    assert abs(sig.shape[0] / sr - motion_length_in_time) < 0.1, f"{filename} does not match the motion length"
    sig = librosa.util.fix_length(sig, size=round(motion_length_in_time * sr))
    assert sr % sample_fps == 0

    chunk_len = int(sr) // sample_fps

    if feat_type == "rmse":
        audio_feature = []

        for n in range(sig.shape[0] // chunk_len):
            chunk = sig[n * chunk_len: (n + 1) * chunk_len]
            # sample audio magnitude chunks more coarsely as the audio feature dimension increases
            feat = [sum(abs(splits**2)) for splits in np.array_split(chunk, feat_dim)]
            audio_feature.append(feat)

        audio_feature = torch.tensor(audio_feature, dtype=torch.float32)
    
    elif "spectrogram" in feat_type:
        # n_fft should be larger than win_length (chunk_len) and be a power of 2
        n_fft = 2 ** np.ceil(np.log2(chunk_len)).astype(int)
        y = librosa.stft(sig, n_fft=n_fft, hop_length=chunk_len, win_length=chunk_len)

        # spectrogram
        magnitude = np.abs(y)

        if "mel" in feat_type:
            # mel-spectrogram
            S = librosa.feature.melspectrogram(S=magnitude ** 2, sr=sr)
            audio_feature = librosa.power_to_db(S, ref=np.max)
        else:
            audio_feature = librosa.amplitude_to_db(magnitude)
        
        # dimension increased due to padding on first and end
        audio_feature = audio_feature.transpose()[1:]
        audio_feature = torch.from_numpy(audio_feature).float()
        audio_feature = F.interpolate(audio_feature.expand(1, 1, -1, -1), size=(audio_feature.shape[0], feat_dim)).squeeze()
    
    elif feat_type == "mfcc":
        # MFCC with feature length of feature dimension
        mfcc = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=feat_dim, hop_length=chunk_len, win_length=chunk_len)
        audio_feature = preprocessing.minmax_scale(mfcc, axis=1)

        # dimension increased due to padding on first and end
        audio_feature = audio_feature.transpose()[1:]
        audio_feature = torch.from_numpy(audio_feature).float()
    
    elif feat_type == "onset" or feat_type == "tempogram":
        # compute local onset autocorrelation
        onset_env = librosa.onset.onset_strength(y=sig, sr=sr, hop_length=chunk_len // feat_dim)
        
        if feat_type == 'tempogram':
            tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=chunk_len)

            # global tempo
            tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=chunk_len)[0]

            audio_feature = tempogram.transpose()[1:]
            audio_feature = torch.from_numpy(audio_feature).float()
            audio_feature = F.interpolate(audio_feature.expand(1, 1, -1, -1), size=(audio_feature.shape[0], feat_dim)).squeeze()
        else:
            audio_feature = onset_env[1:]
            audio_feature = torch.from_numpy(audio_feature).float()
            audio_feature = (audio_feature - audio_feature.min()) / (audio_feature.max() - audio_feature.min())
            audio_feature = audio_feature.view(-1, feat_dim)

    
    elif feat_type == "tkeo":
        tkeo = []

        for t in range(1, sig.shape[0] - 1):
            feat = sig[t] ** 2 - sig[t + 1] * sig[t - 1]
            tkeo.append(feat)
        
        tkeo_np = np.zeros_like(sig)
        tkeo_np[1:-1] = np.array(tkeo)

        audio_feature = []
        # sample the signal to make it sparse
        for n in range(sig.shape[0] // chunk_len):
            chunk = tkeo_np[n * chunk_len: (n + 1) * chunk_len]
            # sample audio magnitude chunks more coarsely as the audio feature dimension increases
            feat = [np.mean(splits) for splits in np.array_split(chunk, feat_dim)]
            audio_feature.append(feat)
        
        audio_feature = torch.tensor(audio_feature, dtype=torch.float32)
    
    elif feat_type == "onset+mfcc":
        # compute local onset autocorrelation
        onset_env = librosa.onset.onset_strength(y=sig, sr=sr, hop_length=chunk_len)
        onset_env = onset_env[1:]  # (T,)

        # MFCC with feature length of feature dimension of (feat_dim - 1), one for onset envelop
        mfcc = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=feat_dim - 1, hop_length=chunk_len, win_length=chunk_len)
        mfcc = preprocessing.minmax_scale(mfcc, axis=1)
        mfcc = mfcc.transpose()[1:]  # (T, feat_dim - 1)

        # concatenate features
        audio_feature = np.concatenate([onset_env[:, np.newaxis], mfcc], axis=-1)  # (T, feat_dim)
        audio_feature = torch.from_numpy(audio_feature).float()
    
    elif feat_type == "rmse+onset":
        # calculate RMSE
        rmse = []
        for n in range(sig.shape[0] // chunk_len):
            chunk = sig[n * chunk_len: (n + 1) * chunk_len]
            # sample audio magnitude chunks more coarsely as the audio feature dimension increases
            feat = [sum(abs(splits**2)) for splits in np.array_split(chunk, feat_dim - 1)]
            rmse.append(feat)
        
        rmse = torch.tensor(rmse, dtype=torch.float32)
        rmse = (rmse - rmse.min()) / (rmse.max() - rmse.min())
        
        # compute local onset autocorrelation
        onset_env = librosa.onset.onset_strength(y=sig, sr=sr, hop_length=chunk_len)
        onset_env = onset_env[1:]  # (T,)
        onset_env = torch.from_numpy(onset_env).float()[:, None]
        onset_env = (onset_env - onset_env.min()) / (onset_env.max() - onset_env.min())

        # concatenate features
        audio_feature = torch.cat([rmse, onset_env], -1)
    
    else:
        raise NotImplementedError("Unsupported audio feature type!")

    return audio_feature