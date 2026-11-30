"""Train with Restormer's own basicsr training loop, with the BTL/ext components plugged in (P3).

Same CLI as Restormer/basicsr/train.py; run it from Restormer/ (the YAML uses paths relative to it):
    cd Restormer && python ../scripts/train_ext.py -opt ../configs/E12_small_L1_fft.yml --launcher none

What it adds: before basicsr reads the YAML we call ext.register(), so that `network_g.type` /
`pixel_opt.type` may name the classes of BTL/ext (RestormerPlainFFN, RestormerNoDWAttn, L1FFTLoss).
Everything else (data, progressive-learning loop, AdamW, scheduler, validation, checkpoints) is basicsr's code,
unchanged. Training resumes by itself: if experiments/<name>/training_states/*.state exists, basicsr.train.main()
reloads the newest one (weights net_g_<iter>.pth, optimiser, scheduler, iteration) -- just start the same command again.
"""
import os
import sys

BTL = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BTL)  # `import ext` (BTL/ext)

import ext  # noqa: E402

ext.register()

from basicsr.train import main  # noqa: E402

if __name__ == '__main__':
    main()
