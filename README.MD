# LSLM: Listening-while-Speaking Language Model

An independent research implementation inspired by Ma et al., [Language Model Can Listen While Speaking](https://arxiv.org/abs/2408.02622) (2024). The goal is to explore full-duplex speech interaction: a system should be able to listen for an interruption while it is still speaking.

**Status:** experimental PyTorch architecture, plus a runnable local interaction baseline. No trained end-to-end LSLM checkpoint or reproduction of the paper's reported scores is included. The baseline below does not run the neural model.

## Try the local demo

The browser demo implements the listening-while-speaking interaction with a microphone, local browser/OS text-to-speech and a calibrated energy detector. It logs threshold-trigger timings so the interaction and measurement harness can be exercised on ordinary hardware. No paid API, GPU, remote hosting or model downloads are needed.

```bash
git clone https://github.com/sanowl/LSLM-Listening-while-Speaking-Language-Model.git
cd LSLM-Listening-while-Speaking-Language-Model
python3 -m http.server 8000 --bind 127.0.0.1
```

Open **http://localhost:8000/demo/** in Chrome or another browser with microphone and local text-to-speech support.

1. Use headphones to reduce echo.
2. Enable the microphone, allow the browser permission, and stay quiet during the calibration.
3. Click **Start speaking** and interrupt the reading by speaking.
4. Inspect the measured time from first above-threshold microphone frame to detector trigger and export the event log.

The demo only uses a local speech-synthesis voice; some browsers or OS configurations do not provide one. It does not record or upload the microphone stream. Loud noises can also trigger it; it is a simple audio-energy baseline, not semantic interruption detection or a trained full-duplex model. Real-device microphone and TTS behavior should be checked on the target computer.

### Reproduce the detector checks

Requires Node.js 20+; no npm install or other dependencies.

```bash
node --test demo/detector.test.mjs
```

Verified Jan 2027 on Node.js 24.24.0: **5/5 unit tests passed** (RMS, calibration, transient rejection, sustained interruption, and reset between playback turns). The HTML module syntax and control IDs were also checked. These are deterministic implementation checks, not speech recognition, speech quality, model latency, or benchmark accuracy numbers.

## Model architecture

The research code explores these components:

| Component | Implementation |
| --- | --- |
| Speaking encoder | Text embedding, positional encoding, learned audio codebook |
| Listening encoder | Wav2Vec2 audio features projected to the model dimension |
| Fusion | Configurable early, middle and late feature fusion |
| Decoder | Transformer decoder predicting vocabulary tokens and an interruption token |
| Turn-taking | Bidirectional LSTM with a sigmoid detection head |
| Vocoder | Experimental token-to-waveform component |

### Repository layout

- `model.py` – experimental neural architecture
- `dataset.py` – synthetic audio/text dataset and collation
- `train.py` – training and evaluation loops
- `main.py` – experimental training/evaluation entry point
- `tests.py` – original example evaluation helpers (not a verified benchmark suite)
- `visualization.py` – attention and quantization plotting
- `demo/` – independent, runnable browser interaction and detector tests

### Research implementation limitations

The current `main.py` experiment uses dummy Gaussian audio and placeholder text, not a real conversational speech dataset. It needs further work before a reproducible full training run: text and Wav2Vec2 feature sequence lengths must be aligned before fusion, tokenizer vocabulary sizes must match the embedding and output vocabulary, and the generation/evaluation paths and fusion ablations need validation. The local demo intentionally does not hide these gaps or claim to be model inference.

The next milestone is to train or fine-tune the interruption head with labeled interruption/non-interruption cases, evaluate it against this RMS baseline on a held-out set, and report precision, recall, F1, false-trigger rate, and interruption latency. A full audio generation checkpoint and real conversational data are separate milestones. No quantitative model-quality result is reported until it is measured.

## Citation

Please cite the original research when using this implementation:

```bibtex
@article{ma2024language,
  title={Language Model Can Listen While Speaking},
  author={Ma, Ziyang and Song, Yakun and Du, Chenpeng and Cong, Jian and Chen, Zhuo and Wang, Yuping and Wang, Yuxuan and Chen, Xie},
  journal={arXiv preprint arXiv:2408.02622},
  year={2024}
}
```

## License

MIT; see [LICENSE](LICENSE). Thanks to the original authors for their research into full-duplex speech interaction.
