"""P4 / task 2: why does tile 384/64 (E09) lose to full-frame (E04) on 57 of the 1111 GoPro test images?

CPU only, streams one image at a time (input, GT, E04 output, E09 output). No model is run.
Writes
    results/P4_tile_failure_features.csv   one row per image: PSNRs, cheap input/GT statistics, where the extra error sits
    results/P4_tile_failure_summary.csv    feature-by-feature comparison "tile loses" (57) vs "tile wins" (1054)
    results/P4_tile_failure_sequences.csv  per GoPro sequence: how many loss images and how large
    results/P4_tile_failure_worst.csv      the images with the largest loss (per-window detail)
    results/figures/P4_tile_failure_stats.png   sequences, delta histogram, feature scatter plots, seam-vs-window share
    results/figures/P4_tile_loss_maps.png       signed error-difference maps of the worst images with the window grid
Everything is exploratory: features are cheap proxies chosen before looking at the result (blur severity, brightness, flat area,
window heterogeneity), p-values are NOT corrected for the number of features, and any "explanation" is a hypothesis.

Definitions (luma = BT.601 Y of RGB in [0,1]; g = mean |forward difference| of luma, i.e. average gradient magnitude):
  delta            PSNR(E09 tile 384/64) - PSNR(E04 full-frame), dB; loss image = delta < 0
  input_psnr       PSNR of the blurry input vs GT (blur severity: lower = more blur / motion)
  blur_ratio       g(input) / g(GT): 1 = no gradient lost to blur, small = strongly blurred
  gt_grad          g(GT): amount of texture/detail in the scene
  gt_dark          fraction of GT pixels with luma < 0.15;  gt_flat: fraction with GT gradient < 0.01 (textureless)
  win_grad_cv      coefficient of variation of g(input) over the 8 window columns x halves ("cells"): scene heterogeneity
  win_mean_dev     max over cells |mean luma(input cell) - mean luma(input image)|
  excess           per-pixel (tile error^2 - full error^2), mean over RGB. Positive = tile worse there.
  seam_share       share of the NET excess inside +-16 px of a window border (x in 320,384,640,704,896,1024; y in 320,336,384,704),
                   compared with the area share of that band (a uniform spread would give seam_share = area_share)
  worst_cell_share share of the (positive) excess that falls into the single worst cell; worst_cell_grad_ratio = g(input) of that
                   cell / g(input) of the whole image (>1: the loss sits in a more detailed than average part of the scene)
  mse_full_c<k>, mse_tile_c<k>  MSE (RGB) of the full-frame / tile output inside cell k (k = 0..7: 4 columns x 2 halves, row-major; cells 0 and 4 = the
                   left column x < 352 px); the cell gain is 10 log10(mse_full / mse_tile), >0 = tile better
  lowfreq_share    share of the tile's MSE that survives a Gaussian blur (sigma 8 px) of the error: colour / brightness / low-frequency
                   error rather than edges
"""
import csv
import os
import sys

import cv2
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from p4_common import (BTL, FIG, GRID, H, INK, INK2, MUTED, RES, SURF, W, C_BLUE, C_ORANGE,  # noqa: E402
                       SUBSET, per_image, read_gt, read_input, read_out, luma, sequence, tile_windows, check_runs)

XB = [352, 672, 960]          # cell boundaries between the 4 window columns (midpoints of window centres)
YB = [360]                    # two halves
SEAM_X, SEAM_Y = [320, 384, 640, 704, 896, 1024], [320, 336, 384, 704]
SEAM_PX = 16


def grad_mag(y):
    """|forward difference| averaged over both directions, per pixel (H x W, last row/col repeated)."""
    gx = np.abs(np.diff(y, axis=1, append=y[:, -1:]))
    gy = np.abs(np.diff(y, axis=0, append=y[-1:, :]))
    return 0.5 * (gx + gy)


def cells():
    xs, ys = [0] + XB + [W], [0] + YB + [H]
    return [(slice(ys[j], ys[j + 1]), slice(xs[i], xs[i + 1])) for j in range(len(ys) - 1) for i in range(len(xs) - 1)]


CELLS = cells()


def seam_mask():
    m = np.zeros((H, W), bool)
    for x in SEAM_X:
        m[:, max(0, x - SEAM_PX):x + SEAM_PX] = True
    for y in SEAM_Y:
        m[max(0, y - SEAM_PX):y + SEAM_PX, :] = True
    return m


SEAM = seam_mask()
SEAM_AREA = float(SEAM.mean())


def psnr(mse):
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def features(name, p_full, p_tile, p_in):
    inp, gt = read_input(name), read_gt(name)
    f, t = read_out('R_full', name), read_out('R_t384', name)
    yi, yg = luma(inp), luma(gt)
    gi, gg = grad_mag(yi), grad_mag(yg)
    row = dict(name=name, sequence=sequence(name), psnr_full=p_full, psnr_tile=p_tile, delta=p_tile - p_full, input_psnr=p_in,
               blur_ratio=float(gi.mean() / gg.mean()), gt_grad=float(gg.mean()), gt_mean=float(yg.mean()),
               gt_dark=float((yg < 0.15).mean()), gt_flat=float((gg < 0.01).mean()))
    cg = np.array([gi[c].mean() for c in CELLS])
    cm = np.array([yi[c].mean() for c in CELLS])
    row['win_grad_cv'] = float(cg.std() / cg.mean())
    row['win_mean_dev'] = float(np.abs(cm - yi.mean()).max())
    ef, et = ((f - gt) ** 2).mean(2), ((t - gt) ** 2).mean(2)
    ex = et - ef
    tot = ex.sum()
    row['seam_share'] = float(ex[SEAM].sum() / tot) if tot > 0 else np.nan
    pos = np.array([np.clip(ex[c], 0, None).sum() for c in CELLS])
    k = int(pos.argmax())
    row['worst_cell'] = k
    row['worst_cell_share'] = float(pos[k] / max(pos.sum(), 1e-12))
    row['worst_cell_grad_ratio'] = float(cg[k] / cg.mean())
    for k, c in enumerate(CELLS):
        row[f'mse_full_c{k}'] = float(ef[c].mean())
        row[f'mse_tile_c{k}'] = float(et[c].mean())
    lt = cv2.GaussianBlur(t - gt, (0, 0), 8)
    lf = cv2.GaussianBlur(f - gt, (0, 0), 8)
    row['lowfreq_share_tile'] = float((lt ** 2).mean() / et.mean())
    row['lowfreq_share_full'] = float((lf ** 2).mean() / ef.mean())
    row['bias_full'] = float(np.abs((f - gt).mean((0, 1))).mean())
    row['bias_tile'] = float(np.abs((t - gt).mean((0, 1))).mean())
    return row


def auc(x, is_loss):
    """P(feature of a random loss image > feature of a random other image) (Mann-Whitney U / (n1 n2))."""
    u = stats.mannwhitneyu(x[is_loss], x[~is_loss], alternative='two-sided')
    return u.statistic / (is_loss.sum() * (~is_loss).sum()), u.pvalue


def main():
    check_runs()
    os.makedirs(FIG, exist_ok=True)
    pf, pt, pi = per_image('R_full'), per_image('R_t384'), per_image('R_full', 'input_psnr')
    names = sorted(pf)
    out_csv = os.path.join(RES, 'P4_tile_failure_features.csv')
    rows = []
    for i, n in enumerate(names):
        rows.append(features(n, pf[n], pt[n], pi[n]))
        if i % 100 == 0:
            print(f'{i}/{len(names)}', flush=True)
    keys = list(rows[0])
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows([{k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows])   # 6 significant digits keep the CSV small
    print('wrote', out_csv)
    analyse(rows)


def analyse(rows):
    A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ('name', 'sequence')}
    seqs = np.array([r['sequence'] for r in rows])
    delta = A['delta']
    loss = delta < 0
    print(f'loss images: {loss.sum()}/{len(loss)} ({loss.mean():.1%}); mean delta {delta.mean():+.3f}; mean loss {delta[loss].mean():+.3f}')
    # -- per sequence
    seq_rows = []
    for s in sorted(set(seqs)):
        m = seqs == s
        seq_rows.append(dict(sequence=s, n=int(m.sum()), n_loss=int(loss[m].sum()), frac_loss=float(loss[m].mean()),
                             mean_delta=float(delta[m].mean()), min_delta=float(delta[m].min()),
                             n_loss_over_1dB=int((delta[m] < -1).sum()), sum_loss_db=float(delta[m & loss].sum())))
    with open(os.path.join(RES, 'P4_tile_failure_sequences.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(seq_rows[0]))
        w.writeheader()
        w.writerows(seq_rows)
    for r in seq_rows:
        print(f"  {r['sequence']}: {r['n_loss']:2d}/{r['n']:3d} loss, mean {r['mean_delta']:+.2f}, min {r['min_delta']:+.2f}, <-1 dB: {r['n_loss_over_1dB']}")
    print('loss < -1 dB:', int((delta < -1).sum()), ' < -0.25 dB:', int((delta < -0.25).sum()), ' median loss:', float(np.median(delta[loss])))
    # -- feature comparison
    feats = ['psnr_full', 'input_psnr', 'blur_ratio', 'gt_grad', 'gt_mean', 'gt_dark', 'gt_flat', 'win_grad_cv', 'win_mean_dev',
             'lowfreq_share_full', 'bias_full']
    sm_rows = []
    big = delta < -1
    for k in feats:
        x = A[k]
        a, p = auc(x, loss)
        rho, prho = stats.spearmanr(x, delta)
        a1, p1 = auc(x, big) if big.sum() > 3 else (np.nan, np.nan)
        sm_rows.append(dict(feature=k, median_loss=float(np.median(x[loss])), median_rest=float(np.median(x[~loss])),
                            auc_loss_vs_rest=float(a), p_mannwhitney=float(p), spearman_vs_delta=float(rho), p_spearman=float(prho),
                            median_loss_over_1dB=float(np.median(x[big])), auc_over_1dB_vs_rest=float(a1)))
    with open(os.path.join(RES, 'P4_tile_failure_summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(sm_rows[0]))
        w.writeheader()
        w.writerows(sm_rows)
    print(f"{'feature':22s} {'med loss':>9s} {'med rest':>9s} {'AUC':>6s} {'p':>9s} {'rho':>6s} {'p_rho':>9s} | >1dB med  AUC")
    for r in sm_rows:
        print(f"{r['feature']:22s} {r['median_loss']:9.4f} {r['median_rest']:9.4f} {r['auc_loss_vs_rest']:6.2f} {r['p_mannwhitney']:9.1e} "
              f"{r['spearman_vs_delta']:6.2f} {r['p_spearman']:9.1e} | {r['median_loss_over_1dB']:9.4f} {r['auc_over_1dB_vs_rest']:5.2f}")
    # -- where does the extra error sit (loss images only)
    print(f'seam band area share {SEAM_AREA:.3f}; seam_share of net excess in loss images: median {np.nanmedian(A["seam_share"][loss]):.3f}'
          f' (loss > 1 dB: {np.nanmedian(A["seam_share"][big]):.3f}); worst-cell share median {np.median(A["worst_cell_share"][loss]):.2f}'
          f' (> 1 dB: {np.median(A["worst_cell_share"][big]):.2f}; uniform over 8 cells would be 0.125)')
    print(f'worst_cell_grad_ratio in loss images: median {np.median(A["worst_cell_grad_ratio"][loss]):.2f} (>1 dB: '
          f'{np.median(A["worst_cell_grad_ratio"][big]):.2f}); worst cell index counts (loss):',
          np.bincount(A['worst_cell'][loss].astype(int), minlength=8).tolist())
    print(f'lowfreq share of MSE: full {np.median(A["lowfreq_share_full"]):.3f} / tile {np.median(A["lowfreq_share_tile"]):.3f} (all images); '
          f'loss images: full {np.median(A["lowfreq_share_full"][loss]):.3f} / tile {np.median(A["lowfreq_share_tile"][loss]):.3f}')
    print(f'|bias| (mean over RGB, in 0-1): all full {A["bias_full"].mean():.5f} tile {A["bias_tile"].mean():.5f}; '
          f'loss full {A["bias_full"][loss].mean():.5f} tile {A["bias_tile"][loss].mean():.5f}')
    worst = np.argsort(delta)[:12]
    wk = ['name', 'psnr_full', 'psnr_tile', 'delta', 'input_psnr', 'blur_ratio', 'gt_grad', 'win_grad_cv', 'seam_share',
          'worst_cell', 'worst_cell_share', 'worst_cell_grad_ratio', 'lowfreq_share_tile']
    with open(os.path.join(RES, 'P4_tile_failure_worst.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(wk)
        for i in worst:
            w.writerow([rows[i][k] for k in wk])
    for i in worst[:8]:
        print(' ', {k: (round(rows[i][k], 3) if isinstance(rows[i][k], float) else rows[i][k]) for k in wk})
    cell_gain = 10 * np.log10(np.stack([A[f'mse_full_c{k}'] for k in range(8)], 1) / np.maximum(np.stack([A[f'mse_tile_c{k}'] for k in range(8)], 1), 1e-12))
    cell_analysis(cell_gain, loss, big)
    cross_model(rows)
    worst_cell_sharpness(rows)
    figure_stats(rows, A, seqs, loss, seq_rows, cell_gain)
    figure_maps([rows[i]['name'] for i in worst[:4]], rows)


def cell_analysis(cell_gain, loss, big):
    """Is the tile result systematically worse in some part of the frame? (cell gain in dB per cell, over all images / loss images)"""
    xs, ys = [0] + XB + [W], [0] + YB + [H]
    with open(os.path.join(RES, 'P4_tile_failure_cells.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['cell', 'y0', 'y1', 'x0', 'x1', 'mean_gain_all_db', 'median_gain_all_db', 'frac_images_tile_worse', 'mean_gain_loss_images_db'])
        for k in range(8):
            j, i = divmod(k, 4)
            w.writerow([k, ys[j], ys[j + 1], xs[i], xs[i + 1], f'{cell_gain[:, k].mean():.3f}', f'{np.median(cell_gain[:, k]):.3f}',
                        f'{(cell_gain[:, k] < 0).mean():.3f}', f'{cell_gain[loss, k].mean():.3f}'])
    print('cell gain (dB), mean over all 1111 images (row 0 = top half, row 1 = bottom half; columns = window columns 0..3):')
    print(np.round(cell_gain.mean(0).reshape(2, 4), 3))
    print('median over all images:\n', np.round(np.median(cell_gain, 0).reshape(2, 4), 3))
    print('fraction of images where the cell is worse with tiling:\n', np.round((cell_gain < 0).mean(0).reshape(2, 4), 3))
    print('mean over the 57 loss images:\n', np.round(cell_gain[loss].mean(0).reshape(2, 4), 3))


def cross_model(rows):
    """Are the images where tiling hurts the same for different models? (per-image PSNR gain of tile 384 vs full-frame, 112-image subset, CSVs only)"""
    pairs = {'Restormer': ('R_t384_112', 'R_full112'), 'NAFNet no TLC': ('NAF_noTLC_t384', 'NAF_noTLC'), 'MPRNet': ('MPR_t384', 'MPR_full112')}
    g = {}
    for lab, (kt, kf) in pairs.items():
        pt, pf = per_image(kt), per_image(kf)
        g[lab] = np.array([pt[n] - pf[n] for n in SUBSET])
    labs = list(g)
    print('tile 384 gain per model on the 112 subset: ' + ', '.join(f'{k}: mean {g[k].mean():+.3f}, n loss {(g[k] < 0).sum()}' for k in labs))
    for a in range(3):
        for b in range(a + 1, 3):
            rho, p = stats.spearmanr(g[labs[a]], g[labs[b]])
            print(f'  Spearman(tile gain {labs[a]}, {labs[b]}) = {rho:+.2f} (p = {p:.1e})')
    worst = sorted(rows, key=lambda r: r['delta'])[:8]
    pm, pn, pr = per_image('MPR'), per_image('NAF'), per_image('R_full', 'input_psnr')
    print('8 worst tile losses, PSNR (dB): input / Restormer full / Restormer tile384 / MPRNet / NAFNet+TLC')
    for r in worst:
        n = r['name']
        print(f"  {n}: {pr[n]:.2f} / {r['psnr_full']:.2f} / {r['psnr_tile']:.2f} / {pm[n]:.2f} / {pn[n]:.2f}")


def worst_cell_sharpness(rows):
    """In the cell that holds most of the extra error of the 8 worst images: is the tile output blurrier / shifted in brightness than the full-frame one?
    (mean gradient magnitude of the output divided by that of the GT; mean luma difference tile - full)"""
    print('8 worst images, worst cell: gradient ratio to GT (input / full / tile) and mean luma shift tile - full')
    for r in sorted(rows, key=lambda r: r['delta'])[:8]:
        n, c = r['name'], CELLS[int(r['worst_cell'])]
        gt, inp, f, t = luma(read_gt(n)), luma(read_input(n)), luma(read_out('R_full', n)), luma(read_out('R_t384', n))
        g = lambda y: grad_mag(y)[c].mean() / grad_mag(gt)[c].mean()  # noqa: E731
        print(f"  {n} cell {int(r['worst_cell'])}: {g(inp):.2f} / {g(f):.2f} / {g(t):.2f}; luma shift {(t[c] - f[c]).mean():+.4f}")


# ---------------------------------------------------------------------------------------------------- figures
def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)


def figure_stats(rows, A, seqs, loss, seq_rows, cell_gain):
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.0), facecolor=SURF)
    # (a) loss images per sequence
    ax = axs[0, 0]
    style(ax)
    lab = [r['sequence'].replace('_11_', '/').replace('GOPR', '') for r in seq_rows]
    y = np.arange(len(seq_rows))
    ax.barh(y, [100 * r['frac_loss'] for r in seq_rows], color=C_ORANGE, height=0.6)
    for yi, r in zip(y, seq_rows):
        ax.text(100 * r['frac_loss'] + 0.8, yi, f"{r['n_loss']}/{r['n']}, worst {r['min_delta']:+.1f} dB", va='center', fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.set_xlabel('% images where tile 384 < full-frame', fontsize=8.5, color=INK2)
    ax.set_title('(a) by sequence: many mild vs few large', fontsize=9.5, color=INK, loc='left')
    # (b) histogram of delta
    ax = axs[0, 1]
    style(ax)
    d = A['delta']
    bins = np.arange(-6.5, 6.75, 0.25)
    ax.hist(d[~loss], bins=bins, color=C_BLUE, alpha=0.85, label=f'tile wins ({(~loss).sum()})')
    ax.hist(d[loss], bins=bins, color=C_ORANGE, alpha=0.95, label=f'tile loses ({loss.sum()})')
    ax.set_yscale('log')
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel('PSNR(tile 384) - PSNR(full-frame), dB', fontsize=8.5, color=INK2)
    ax.set_ylabel('images (log)', fontsize=8.5, color=INK2)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title('(b) per-image gain, 1111 images', fontsize=9.5, color=INK, loc='left')
    # (c) delta vs blur severity (blur_ratio = gradient of input / gradient of GT), with binned means; (d) share of loss images per bin
    bins = [0, 0.45, 0.55, 0.65, 0.75, 0.85, 1.5]
    x = A['blur_ratio']
    ax = axs[0, 2]
    style(ax)
    ax.scatter(x[~loss], d[~loss], s=5, color=C_BLUE, alpha=0.35, lw=0, label='tile wins')
    ax.scatter(x[loss], d[loss], s=14, color=C_ORANGE, alpha=0.95, lw=0.4, edgecolor=SURF, label='tile loses')
    mids, means, fr, cnt = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (x >= lo) & (x < hi)
        mids.append(x[m].mean())
        means.append(d[m].mean())
        fr.append(100 * loss[m].mean())
        cnt.append(int(m.sum()))
    ax.plot(mids, means, '-o', color=INK, lw=1.4, ms=5, mec=SURF, label='mean per bin')
    ax.axhline(0, color=INK2, lw=0.8)
    rho, _ = stats.spearmanr(x, d)
    ax.text(0.02, 0.04, f'Spearman rho = {rho:+.2f}', transform=ax.transAxes, fontsize=8, color=INK2)
    ax.set_xlabel('blur_ratio (1 = input almost as sharp as GT)', fontsize=8.5, color=INK2)
    ax.set_ylabel('tile - full (dB)', fontsize=8.5, color=INK2)
    ax.legend(fontsize=7.5, frameon=False, loc='upper right')
    ax.set_title('(c) the gain vanishes as the input gets sharper', fontsize=9.5, color=INK, loc='left')
    ax = axs[1, 0]
    style(ax)
    xl = [f'{lo:g}-\n{hi:g}' if hi < 1.4 else f'>{lo:g}' for lo, hi in zip(bins[:-1], bins[1:])]
    ax.bar(range(len(fr)), fr, 0.62, color=C_ORANGE)
    for i, (v, c) in enumerate(zip(fr, cnt)):
        ax.text(i, v + 1.5, f'{v:.0f}%\n(n={c})', ha='center', fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(fr)))
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_xlabel('blur_ratio bin (left = most blurred)', fontsize=8.5, color=INK2)
    ax.set_ylabel('% images where tile 384 < full-frame', fontsize=8.5, color=INK2)
    ax.set_title('(d) loss images are the nearly-sharp ones', fontsize=9.5, color=INK, loc='left')
    # (e) mean tile gain per cell, all images: is some part of the frame systematically worse?
    ax = axs[1, 1]
    cg = cell_gain.mean(0).reshape(2, 4)
    im = ax.imshow(cg, cmap='RdBu', vmin=-1.2, vmax=1.2, aspect='auto')
    for (j, i), v in np.ndenumerate(cg):
        ax.text(i, j, f'{v:+.2f}', ha='center', va='center', fontsize=10, color='white' if abs(v) > 0.7 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['x < 352', '352-672', '672-960', '> 960'], fontsize=8)
    ax.set_yticks(range(2))
    ax.set_yticklabels(['top half', 'bottom half'], fontsize=8)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_title('(e) mean tile gain per cell, dB (blue = tile better)', fontsize=9.5, color=INK, loc='left')
    # (f) where does the extra error sit?
    ax = axs[1, 2]
    style(ax)
    big = d < -1
    cats = [f'all {loss.sum()}\nloss images', f'{big.sum()} images\nloss > 1 dB']
    ss = [np.nanmedian(A['seam_share'][loss]), np.nanmedian(A['seam_share'][big])]
    cs = [np.median(A['worst_cell_share'][loss]), np.median(A['worst_cell_share'][big])]
    x = np.arange(2)
    ax.bar(x - 0.2, ss, 0.36, color=C_BLUE, label=f'inside seam band (area {SEAM_AREA:.0%})')
    ax.bar(x + 0.2, cs, 0.36, color=C_ORANGE, label='in the single worst cell (uniform = 12.5%)')
    ax.axhline(SEAM_AREA, color=C_BLUE, lw=0.8, ls='--')
    ax.axhline(0.125, color=C_ORANGE, lw=0.8, ls='--')
    for xi, v in zip(x - 0.2, ss):
        ax.text(xi, v + 0.015, f'{v:.0%}', ha='center', fontsize=8, color=INK2)
    for xi, v in zip(x + 0.2, cs):
        ax.text(xi, v + 0.015, f'{v:.0%}', ha='center', fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel('median share of the extra error', fontsize=8.5, color=INK2)
    ax.legend(fontsize=7.5, frameon=False, loc='upper left')
    ax.set_title('(f) where the extra error sits', fontsize=9.5, color=INK, loc='left')
    fig.tight_layout()
    p = os.path.join(FIG, 'P4_tile_failure_stats.png')
    fig.savefig(p, dpi=110, facecolor=SURF)
    plt.close(fig)
    print('wrote', p, os.path.getsize(p) // 1024, 'KiB')


def figure_maps(names, rows):
    """Signed error difference (tile - full) with the window grid, for the worst tile-loss images."""
    by = {r['name']: r for r in rows}
    fig, axs = plt.subplots(2, len(names), figsize=(3.7 * len(names), 4.6), facecolor=SURF)
    vmax = 0.08
    xs, ys = tile_windows(384, 64, W), tile_windows(384, 64, H)
    for j, n in enumerate(names):
        inp, gt = read_input(n), read_gt(n)
        f, t = read_out('R_full', n), read_out('R_t384', n)
        d = np.abs(t - gt).mean(2) - np.abs(f - gt).mean(2)
        axs[0, j].imshow(np.clip(read_out('R_full', n), 0, 1)[::2, ::2])
        axs[0, j].set_title(f"{n.replace('GOPR', '')}\nfull {by[n]['psnr_full']:.2f} / tile {by[n]['psnr_tile']:.2f} dB", fontsize=8, color=INK)
        im = axs[1, j].imshow(d[::2, ::2], cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        for ax in (axs[0, j], axs[1, j]):
            for x0 in xs:
                for x in (x0, x0 + 384):
                    ax.axvline(x / 2, color='white', lw=0.5, ls=':', alpha=0.8)
            for y0 in ys:
                for y in (y0, y0 + 384):
                    ax.axhline(y / 2, color='white', lw=0.5, ls=':', alpha=0.8)
            ax.set_xlim(0, W / 2)
            ax.set_ylim(H / 2, 0)
            ax.axis('off')
    cb = fig.colorbar(im, ax=axs[1, :], fraction=0.02, pad=0.01)
    cb.set_label('|tile - GT| - |full - GT|  (red: tile worse, blue: tile better)', fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.savefig(os.path.join(FIG, 'P4_tile_loss_maps.png'), dpi=100, facecolor=SURF, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.join(FIG, 'P4_tile_loss_maps.png'))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--from-csv':   # re-do the analysis/figures from the saved features (no image reading)
        rows = list(csv.DictReader(open(os.path.join(RES, 'P4_tile_failure_features.csv'))))
        for r in rows:
            for k in r:
                if k not in ('name', 'sequence'):
                    r[k] = float(r[k])
        analyse(rows)
    else:
        main()
