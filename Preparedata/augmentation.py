import torch
def random_waveform_transform(x):
    if torch.rand(()) < .8:
        x=x+torch.randn_like(x)*x.square().mean().sqrt()/10**(torch.empty(()).uniform_(0,10)/20)
    return x
def random_spectrogram_transform(x,n_fft=150): return torch.stft(x,n_fft=n_fft,return_complex=True).abs().square()
