# Auto-AVSR VSR model: architecture reference (issue #3)

This describes the LRS3 visual-only (VSR) model from the Auto-AVSR code in
`third_party/auto_avsr`. Unless a path says otherwise, all paths below are
relative to `third_party/auto_avsr/`, and `L12-34` means lines 12-34.

Parameter counts come from building the model on CPU with random weights:
`E2E(odim=5049, modality="video", ctc_weight=0.1)`. These are the same
arguments `lightning.py` passes (`lightning.py` L27). The counts match an
analytic count exactly. The total, **250.38M**, agrees with the "250 M"
listed for every VSR checkpoint in `README.md` L118-123. Software used:
torch 2.11.0, CPU. The counting script is not in the repo.

## Component table

| Component | Structure (VSR config) | Params |
|---|---|---|
| **Input** | 88x88 grayscale mouth crops at 25 fps. Random crop + adaptive time mask for training, center crop for val/test. Normalized with mean 0.421, std 0.165 (`datamodule/transforms.py` L89-105) | - |
| **3D conv stem** | Conv3d 1->64, kernel (5,7,7), stride (1,2,2), pad (2,3,3), no bias. Then BatchNorm3d, **Swish (SiLU)**, MaxPool3d kernel (1,3,3), stride (1,2,2) (`espnet/nets/pytorch_backend/frontend/resnet.py` L203-219). Time is not downsampled. | 15,808 |
| **ResNet-18 trunk (2D, per frame)** | 4 stages x 2 BasicBlocks with channels 64/128/256/512 (`resnet.py` L113-116, L189-193). 3x3 convs, BatchNorm, **Swish** (the default `relu_type="swish"` in `resnet.py` L47, L69-71, L179). 1x1 conv + BN downsample shortcuts (L20-35). Global average pool gives 512-d per frame (L117). The usual ResNet conv1 and fc layers are absent; the 3D stem replaces conv1. | 11,166,976 |
| Front-end total | Output (B, T, 512) | **11,182,784** |
| **Projection** | Linear 512->768 (`espnet/nets/pytorch_backend/e2e_asr_conformer.py` L31) | 393,984 |
| **Conformer encoder** | **12 blocks**, d_model = 768, **12 heads** (d_k = 64), FFN 3072, conv kernel 31 (`e2e_asr_conformer.py` L33-39). Pre-LayerNorm (`encoder/conformer_encoder.py` L221). | **170,451,456** |
| - per block | Macaron layout: ½·FFN -> MHSA -> Conv -> ½·FFN -> LayerNorm (`conformer_encoder.py` L82-83, L96-162) | 14,204,160 |
| - FFN (x2 per block) | Linear 768->3072, **ReLU**, dropout, Linear 3072->768 (`transformer/positionwise_feed_forward.py` L24-30) | 4,722,432 each |
| - MHSA | Relative-position multi-head self-attention (Transformer-XL style): Q/K/V/out projections, a bias-free `linear_pos`, and learned `pos_bias_u`/`pos_bias_v` (`transformer/attention.py` L31-36, L118-127) | 2,953,728 |
| - Conv module | Pointwise conv 768->1536, GLU, depthwise conv k = 31, BatchNorm1d, **Swish**, pointwise conv 768->768 (`conformer_encoder.py` L19-35) | 1,797,888 |
| - LayerNorms | 5 per block (`conformer_encoder.py` L79-88), plus a final `after_norm` (L262) | 7,680 per block (+1,536) |
| **Transformer decoder** | **6 layers**, d = 768, **12 heads**, FFN 3072 with **ReLU**. Pre-LN. Each layer: masked self-attention, cross-attention, FFN (`e2e_asr_conformer.py` L41-47; `decoder/transformer_decoder.py` L22-128, L205-221) | **64,472,505** |
| - token embedding | Embedding 5049x768 + absolute sinusoidal positional encoding, scaled by sqrt(d) (`transformer_decoder.py` L185-189; `transformer/embedding.py` L33-87). Weights are not tied to the output layer. | 3,877,632 |
| - per layer | 2 standard MHA + FFN + 3 LayerNorms | 9,451,776 |
| - output layer | after_norm + Linear 768->5049 (`transformer_decoder.py` L222-225) | 3,882,681 (+1,536 LN) |
| **CTC head** | Dropout 0.1 + Linear 768->5049 on encoder outputs; blank id 0 (`e2e_asr_conformer.py` L49, L57; `espnet/nets/pytorch_backend/ctc.py` L17-28) | **3,882,681** |
| **Total** | | **250,383,410 (~250.4M)** |

### Other hyperparameters

- **Positional encoding**
  - Encoder: relative sinusoidal (`RelPositionalEncoding`, `conformer_encoder.py` L235; `embedding.py` L120-184). This is used with rel-pos attention.
  - Decoder: absolute sinusoidal (`PositionalEncoding`, `transformer_decoder.py` L177, L188).
- **Dropout**
  - Encoder (`conformer_encoder.py` L218-220): residual/FFN dropout 0.1, positional-encoding dropout 0.1, attention-weight dropout 0.0.
  - Decoder (`transformer_decoder.py` L171-174): 0.1 everywhere, including self- and source-attention dropout.
  - CTC: dropout 0.1 before the linear layer (`e2e_asr_conformer.py` L57).
  - LayerDrop: 0.0 (`conformer_encoder.py` L229, L259).
- **Activations**
  - Swish (SiLU): front-end and Conformer conv module.
  - GLU: Conformer conv module.
  - ReLU: every position-wise FFN, both encoder and decoder (`positionwise_feed_forward.py` L30).
  - The encoder's `relu_type="swish"` argument (`conformer_encoder.py` L228) is never used.
  - No PReLU is used. PReLU exists only as a non-default option in `resnet.py`.
- **Vocabulary**
  - The tokenizer is a SentencePiece **unigram** model with `vocab_size=5000` (`spm/train.sh` L1-2; model file `spm/unigram/unigram5000.model`, 5,000 pieces).
  - The model's token list is `<blank>` + the 5,047 entries of `spm/unigram/unigram5000_units.txt` + `<eos>` (`datamodule/transforms.py` L20-31, L152-155). That gives **odim = 5,049**.
  - `<sos>` and `<eos>` share id 5048 (`e2e_asr_conformer.py` L50-51).
  - The units file has 49 entries, mostly digit strings, that are not in the SentencePiece model. Their output rows are never targets, so they have no practical effect.
- **Training loss**
  - L = λ·L_CTC + (1-λ)·L_att, with **λ = 0.1** (`e2e_asr_conformer.py` L81; `--ctc-weight` default 0.1 in `train.py` L161-166; `lightning.py` L27).
  - L_att is label-smoothed cross-entropy with smoothing 0.1, not length-normalized (`e2e_asr_conformer.py` L58).
  - L_CTC is summed and then divided by batch size, with `zero_infinity=True` (`ctc.py` L26-37).
- **Optimization defaults** (`train.py` L131-166; `lightning.py` L48-52; `cosine.py`)
  - Optimizer: AdamW, betas (0.9, 0.98), lr 1e-3, weight decay 0.03.
  - Schedule: 5 warm-up epochs, then cosine decay; 75 epochs total.
  - Batching: at most 1600 frames per GPU batch.
- **Decoding** (`lightning.py` L126-158)
  - Batch beam search with **beam size 40**.
  - Scores combine attention decoder and CTC prefix scores: **0.9 × decoder + 0.1 × CTC** (L142-147).
  - **No language model** (`scorers["lm"] = None`, `lm_weight = 0.0`, L140, L133).
  - Length bonus/penalty: 0 (L132).
  - CTC acts as a partial scorer on the top `int(1.5 × 40) = 60` decoder candidates (`pre_beam_score_key="decoder"`, L157; `espnet/nets/beam_search.py` L42, L91).
  - `eval.py` uses these defaults; it does not override them.

## Methods paragraph (draft)

> We use the visual speech recognition model of Auto-AVSR (Ma et al., 2023), trained on LRS3. Each input is a sequence of 88×88 grayscale mouth-region crops at 25 fps. A visual front-end first applies a 3D convolution (kernel 5×7×7, 64 channels) followed by max-pooling. A 2D ResNet-18 trunk then processes each frame, and global average pooling yields a 512-dimensional feature per frame without temporal downsampling (≈11.2M parameters). These features are linearly projected to 768 dimensions. They are then fed to a 12-block Conformer encoder (d_model = 768, 12 attention heads, feed-forward dimension 3072, depthwise-convolution kernel 31, relative sinusoidal positional encoding; ≈170.5M parameters). A 6-layer Transformer decoder with the same width and number of heads (≈64.5M parameters) generates SentencePiece unigram tokens (5,000-piece vocabulary; 5,049-way output layer). A CTC head on the encoder outputs (≈3.9M parameters) provides an auxiliary objective. The full model has ≈250.4M parameters. It is trained with a hybrid loss, 0.1·L_CTC + 0.9·L_att, where L_att is cross-entropy with label smoothing 0.1. At inference, we use joint CTC/attention beam search (beam size 40, CTC weight 0.1) without an external language model.

## Differences from the claims in issue #3

| Claim | Finding |
|---|---|
| 3D conv + ResNet-18 front-end | **Confirmed.** Conv3d (5,7,7) stem + 2D ResNet-18 trunk ([2,2,2,2] BasicBlocks), Swish activations |
| ~11M front-end params | **Confirmed:** 11,182,784 (11.18M). The 512->768 projection adds 393,984 more. |
| 512->768 projection | **Confirmed** (`e2e_asr_conformer.py` L31) |
| 12 Conformer blocks, d = 768 | **Confirmed.** Also 12 heads, FFN 3072, kernel 31. |
| **~160M encoder params** | **Incorrect: 170,451,456 (≈170.5M).** Each block has 14.2M params: two 4.72M macaron FFNs, 2.95M rel-pos MHSA, and a 1.80M conv module. |
| 6-layer Transformer decoder | **Confirmed.** d = 768, 12 heads, FFN 3072. Its 64.5M params are worth stating (not in the claim). |
| CTC head | **Confirmed.** Linear 768->5049, 3.88M params. CTC weight is 0.1 in both training and decoding. |

Other details that are easy to get wrong:

- **Total size.** The total is 250.4M, matching the README's 250M. A sum of 11 + 160 + decoder would undercount it.
- **FFN activation.** The FFN activation is ReLU, not Swish. This applies to the Conformer FFNs too. Swish is used only in the front-end and the conv module.
- **Vocabulary size.** The output dimension is 5,049, not 5,000.
- **Language model.** The default decoding uses no LM.
