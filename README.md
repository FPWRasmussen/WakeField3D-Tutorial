# WakeField3D tutorial

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FPWRasmussen/WakeField3D-Tutorial/blob/main/tutorial.ipynb)

One notebook for PyWake users. It builds the WakeField3D graph neural network, which predicts the velocity
deficit and the added turbulence around wind farms, compares the pretrained network with PyWake on two farms
drawn with [OOWL](https://oowl-4781ed.pages.windenergy.dtu.dk), and trains a small network from scratch on
PyWake's default set-up or on your own wind farm model.

It runs top to bottom in five to six minutes on a CPU, training included.

## Run it

**Colab:** open the link above and run the cells from the top. The first cell clones this repository and
installs what is missing. A CPU runtime is enough.

**Locally** (Python 3.12 or newer):

```bash
git clone https://github.com/FPWRasmussen/WakeField3D-Tutorial.git
cd WakeField3D-Tutorial
pip install -r requirements.txt jupyter
jupyter lab tutorial.ipynb
```

## Contents

```
tutorial.ipynb             the notebook, with the network
tutorial_utils.py          figure style, point grids, batches, the training set's random farms
weights/wakefield3d.pt     the pretrained network
data/training_scenes.npz   300 scenes of two farms, 600 flows of 512 labelled points
```

## Limits

The pretrained network copies PyWake's default set-up (section 3 of the notebook), lone turbines included, and
has PyWake's limits. A version fine-tuned on RANS-AWF simulations is not shipped. It was trained on farms of 10 or
more turbines with no data within 240 m of a rotor, so it does not cover the near wake or single turbines.
