MossFormer2_SE_48K network code vendored from ClearerVoice-Studio / clearvoice 0.1.2
(https://github.com/modelscope/ClearerVoice-Studio, clearvoice/models/mossformer2_se), Apache License 2.0 (LICENSE).
Change: removed the unused torchinfo import. Feature extraction / decoding is re-implemented in
server/app/engines/clearervoice.py (the pip package pins old soundfile/librosa/opencv and uses
torch.stft(return_complex=False), which newer torch rejects). Weights: HF alibabasglab/MossFormer2_SE_48K.
