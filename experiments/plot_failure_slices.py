"""Plot paired native CT slices for the five prespecified fold-0 tumor failure cases."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
import nibabel as nib
import numpy as np

from tumor_components import DATASET, MODEL


CASES = ("case_00180", "case_00424", "case_00463", "case_00563", "case_00484")
# Reference and prediction are displayed in separate panels with identical CT and field of view.
STYLES = ((2, "#ffeb80", "-", "真值肿瘤"), (1, "#56b4e9", "--", "预测肾实质"),
          (2, "#ff9b42", "-", "预测肿瘤"), (3, "#e99bcb", ":", "预测囊肿"))


def crop_axis(first, last, pixels, length):
    width = min(length, pixels)
    start = min(max(0, (first + last + 1 - width) // 2), length - width)
    return slice(start, start + width)


def focus_crop(target, spacing):
    x, y = np.nonzero(target)
    # Add 20 mm on either side of the selected anatomy and retain surrounding tissue.
    width_mm = max(140., (np.ptp(x) + 1) * spacing[0] + 40.,
                   1.85 * ((np.ptp(y) + 1) * spacing[1] + 40.))
    width = int(np.ceil(width_mm / spacing[0]))
    height = int(np.ceil(width_mm / (1.85 * spacing[1])))
    crop = (crop_axis(x.min(), x.max(), width, target.shape[0]),
            crop_axis(y.min(), y.max(), height, target.shape[1]))
    if np.count_nonzero(target[crop]) != len(x):
        raise ValueError("Selected field of view cuts off the target")
    return crop


def draw_panel(ax, ct, mask, spacing, styles, *, prediction):
    w, h = np.array(ct.shape) * spacing
    ax.imshow(ct.T, origin="lower", extent=(0, w, 0, h), cmap="gray", vmin=-150, vmax=250,
              interpolation="nearest", aspect="equal")
    if prediction:
        overlay = np.zeros((*mask.T.shape, 4), dtype=np.float32)
        for value, color, _, _ in styles:
            overlay[mask.T == value] = to_rgba(color, alpha=.20)
        ax.imshow(overlay, origin="lower", extent=(0, w, 0, h), interpolation="nearest", aspect="equal")
    x = (np.arange(ct.shape[0]) + .5) * spacing[0]
    y = (np.arange(ct.shape[1]) + .5) * spacing[1]
    for value, color, style, _ in styles:
        region = mask == value
        if region.any() and not region.all():
            contour = ax.contour(x, y, region.T, levels=[.5], colors=[color], linestyles=[style],
                                 linewidths=1.35)
            contour.set_path_effects([effects.Stroke(linewidth=2.3, foreground="#222222"), effects.Normal()])
    # Display from the feet: increasing patient-right coordinates point towards screen-left.
    ax.set_xlim(w, 0)
    ax.set_ylim(0, h)
    if not prediction:
        left, bottom = .94 * w, .067 * h
        line, = ax.plot([left, left - 30], [bottom, bottom], color="white", linewidth=2, solid_capstyle="butt")
        line.set_path_effects([effects.Stroke(linewidth=3.5, foreground="black"), effects.Normal()])
        ax.text(left - 15, bottom + .026 * h, "30 mm", color="white", ha="center", va="bottom",
                fontsize=8, path_effects=[effects.withStroke(linewidth=2.4, foreground="black")])
    ax.axis("off")


def plot_case(case, images, references, predictions, axes, row):
    native = [nib.load(path) for path in (images / f"{case}_0000.nii.gz", references / f"{case}.nii.gz",
                                          predictions / f"{case}.nii.gz")]
    if any(img.shape != native[0].shape or not np.allclose(img.affine, native[0].affine, atol=1e-5, rtol=0)
           for img in native[1:]):
        raise ValueError(f"CT, reference and prediction must share the native grid for {case}")
    ras = [nib.as_closest_canonical(img, enforce_diag=True) for img in native]
    ct, ref, pred = (np.asanyarray(img.dataobj) for img in ras)
    spacing = np.array(ras[0].header.get_zooms()[:2], dtype=float)
    truth = ref == 2
    selections = [("最大真值肿瘤层", truth)]
    if case == "case_00484":
        fp = (pred == 2) & ~truth
        selections.append(("最大肿瘤误报层", fp) if fp.any() else ("整例无肿瘤误报，显示真值层", truth))
    for description, target in selections:
        # np.argmax breaks ties at the first slice scanning from inferior to superior.
        z = int(np.argmax(np.count_nonzero(target, axis=(0, 1))))
        crop = focus_crop(target[:, :, z], spacing)
        key = (*crop, z)
        draw_panel(axes[row, 0], ct[key], ref[key], spacing, STYLES[:1], prediction=False)
        draw_panel(axes[row, 1], ct[key], pred[key], spacing, STYLES[1:], prediction=True)
        truth_slice, pred_slice = truth[:, :, z], pred[:, :, z] == 2
        tp = int(np.count_nonzero(truth_slice & pred_slice))
        fp = int(np.count_nonzero(~truth_slice & pred_slice))
        fn = int(np.count_nonzero(truth_slice & ~pred_slice))
        axes[row, 0].set_title(f"{case}   ·   {description}   ·   z={z}", loc="left", fontsize=10, pad=4)
        axes[row, 1].set_title(f"整层肿瘤体素     TP {tp:,}     FP {fp:,}     FN {fn:,}",
                               loc="left", fontsize=10, pad=4)
        print(f"{case}  z={z}  TP={tp} FP={fp} FN={fn}  target pixels={int(target[:, :, z].sum())}")
        row += 1
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--predictions", type=Path, help="Fold-0 validation directory, defaulting to the historical final model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.data_root / "nnUNet_raw" / DATASET
    predictions = args.predictions or args.data_root / "nnUNet_results" / DATASET / MODEL / "fold_0/validation"
    plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "font.size": 10,
                         "text.color": "#17212b", "axes.titlecolor": "#17212b"})
    fig, axes = plt.subplots(6, 2, figsize=(9.2, 17.8))
    fig.subplots_adjust(left=.04, right=.96, bottom=.018, top=.927, wspace=.055, hspace=.22)
    fig.text(.04, .986, "KiTS23 肿瘤失败病例的轴位 CT", fontsize=17, weight="bold", va="top")
    fig.text(.04, .961, "左列为真值，右列为预测   ·   屏幕左为患者右，上方为前   ·   窗宽 400 HU，窗位 50 HU",
             fontsize=10)
    handles = [Line2D([0], [0], color=color, linestyle=style, linewidth=2.5, label=name)
               for _, color, style, name in STYLES]
    for handle in handles:
        handle.set_path_effects([effects.withStroke(linewidth=3.4, foreground="#31414a")])
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.035, .9555), frameon=False,
               ncol=4, handlelength=2.8, borderaxespad=0, columnspacing=2.5)
    row = 0
    for case in CASES:
        row = plot_case(case, raw / "imagesTr", raw / "labelsTr", predictions, axes, row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    main()
