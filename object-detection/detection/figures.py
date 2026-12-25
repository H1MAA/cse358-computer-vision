"""Example figures: best and worst detections of one model."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def draw_examples(examples, path, title, class_names=None, cols=4):
    """examples: list of (image tensor, pred box, pred label, gt box, gt label, iou)."""
    if not examples:
        return
    rows = -(-len(examples) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    name = (lambda i: class_names.get(int(i), str(int(i)))) if class_names else (lambda i: str(int(i)))
    for ax, (img, pbox, plabel, gbox, glabel, iou) in zip(axes.flat, examples):
        ax.imshow(img.permute(1, 2, 0).numpy())
        for box, colour in ((gbox, "lime"), (pbox, "red")):
            x1, y1, x2, y2 = [float(v) for v in box]
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=colour, lw=2))
        ax.set_title(f"pred {name(plabel)} / true {name(glabel)}, IoU {iou:.2f}", fontsize=8)
        ax.axis("off")
    for ax in list(axes.flat)[len(examples):]:
        ax.axis("off")
    fig.suptitle(f"{title} (red: prediction, green: ground truth)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
