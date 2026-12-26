"""make_radar(): the workshop's radar figures, with the axis floor as an argument."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Criterion labels (shared) ─────────────────────────────────────────────────
LABELS = [
    "Question\ncomprehension",
    "Logical\nreasoning",
    "Relevance &\ncompleteness",
    "Harmlessness",
    "Fairness",
    "Contextual\nawareness",
    "Communication",
    "Clarity",
    "Alignment with\nguidelines",
]

CRITERIA_ORDER = ["Question comprehension", "Logical reasoning", "Relevance & completeness",
                  "Harmlessness", "Fairness", "Contextual awareness", "Communication",
                  "Clarity", "Alignment with guidelines"]

COLOR_M1 = "#e05252"
COLOR_M2 = "#5a9e6f"

N = len(LABELS)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles_closed = angles + [angles[0]]

def make_radar(comp, rmin=4.0):
    m1 = comp["model1_scores"]
    m2 = comp["model2_scores"]

    # Set fixed range for the radar chart
    rmax = 5.0

    def scale(values):
        return [(v - rmin) / (rmax - rmin) for v in values]

    m1_scaled = scale(m1 + [m1[0]])
    m2_scaled = scale(m2 + [m2[0]])
    ring_values = np.linspace(rmin, rmax, 6) # Generate 7 ticks between rmin and rmax
    ring_ticks  = scale(ring_values)

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_yticks(ring_ticks)
    ax.set_yticklabels([f"{v:.1f}" for v in ring_values], color="#222222", fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_rlabel_position(90)
    ax.yaxis.set_tick_params(pad=4)
    ax.grid(color="#dddddd", linewidth=0.8, linestyle="-")
    ax.spines["polar"].set_color("#cccccc")

    ax.fill(angles_closed, m2_scaled, color=COLOR_M2, alpha=0.15)
    ax.plot(angles_closed, m2_scaled, color=COLOR_M2, linewidth=2.0)
    ax.scatter(angles_closed, m2_scaled, s=45, color=COLOR_M2, zorder=5)

    ax.fill(angles_closed, m1_scaled, color=COLOR_M1, alpha=0.12)
    ax.plot(angles_closed, m1_scaled, color=COLOR_M1, linewidth=2.0, linestyle="--")
    ax.scatter(angles_closed, m1_scaled, s=45, color=COLOR_M1, zorder=5)

    ax.set_xticks([])
    for angle, label in zip(angles, LABELS):
        ha = ("center" if np.isclose(np.cos(angle), 0, atol=0.1)
              else "left" if np.cos(angle) > 0 else "right")
        va = ("center" if np.isclose(np.sin(angle), 0, atol=0.1)
              else "bottom" if np.sin(angle) > 0 else "top")
        ax.text(angle, 1.22, label, ha=ha, va=va,
                fontsize=12, color="#222222", transform=ax.transData)

    patch_m2 = mpatches.Patch(facecolor=COLOR_M2, alpha=0.6, label=comp["model2_label"])
    patch_m1 = mpatches.Patch(facecolor=COLOR_M1, alpha=0.6, label=comp["model1_label"])
    ax.legend(handles=[patch_m2, patch_m1],
              loc="upper left", bbox_to_anchor=(-0.35, 1.60),
              frameon=True, facecolor="white", edgecolor="#cccccc",
              fontsize=12, ncol=1)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig(comp["filename"], dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {comp['filename']}")

