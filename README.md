# cnn_lip_reader
## Data and checkpoints
GRID, WildVSR and the fine-tuned checkpoints are in Google Drive: https://drive.google.com/drive/folders/1aLOBgWQLwZZvdoNuCamr7eMC3wuNnrFw?usp=sharing
See `data/README.md` for the folder layout. Put checkpoints in `checkpoints/`.

## Setup
```
python3.11 -m venv .venv && source env.sh && pip install -r requirements.txt
git clone https://github.com/mpc001/auto_avsr third_party/auto_avsr
gdown 12PNM5szUsk_CuaV1yB9dL_YWvSM1zvAd -O checkpoints/vsr_trlrs3_base.pth   # LRS3 visual-only
python src/preprocess.py --split train --n 100   # mouth crops -> data/crops/grid_train/ (n = clips per speaker)
```
Crops are uint8 (T, 96, 96) grayscale `.npy` with a `manifest.csv` (id,transcript,num_frames).
