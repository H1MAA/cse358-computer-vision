"""Figure helpers: a panel showing each stage of the pipeline."""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def save_steps(image, result, path):
    space = result["space"]
    roi = result["roi"]
    with_roi = image.copy()
    cv2.polylines(with_roi, [roi], isClosed=True, color=(0, 200, 255), thickness=2)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    panels = [
        (cv2.cvtColor(with_roi, cv2.COLOR_BGR2RGB), "input with region of interest", None),
        (result["edges"], "Canny edges after median blur", "gray"),
        (result["masked"], "edges inside the region", "gray"),
    ]
    for ax, (img, title, cmap) in zip(axes[0], panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    ax = axes[1, 0]
    extent = [0, 180, space.rhos[-1], space.rhos[0]]
    ax.imshow(np.log1p(space.accumulator), aspect="auto", extent=extent, cmap="magma")
    for rho, theta, _ in result["peaks"]:
        ax.plot(np.rad2deg(theta), rho, "o", mfc="none", mec="cyan", ms=10, mew=1.5)
    ax.set_xlabel("theta (degrees)")
    ax.set_ylabel("rho (pixels)")
    ax.set_title("Hough accumulator (log votes), picked peaks circled")

    ax = axes[1, 1]
    ax.imshow(cv2.cvtColor(result["output"], cv2.COLOR_BGR2RGB))
    ax.set_title(f"{len(result['peaks'])} detected lines, clipped to the region")
    ax.axis("off")
    axes[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
