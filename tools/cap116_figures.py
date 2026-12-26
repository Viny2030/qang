"""Figuras del capítulo 116 y del artículo: grafos causales, esfera de Bloch y circuitos.

Uso: python tools/cap116_figures.py  (escribe en book/{es,en}/figuras/cap116/)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

LANG = "en"
ES = {
    "(a) Direct cause": "(a) Causa directa",
    "discarded": "descartado",
    "(a) Direct cause: channel": "(a) Causa directa: canal",
    "(b) Common cause: shared state": "(b) Causa común: estado compartido",
    "(c) Intervention do(A)": "(c) Intervención do(A)",
    "prepare": "preparar",
    "Channel (direct cause)": "Canal (causa directa)",
    "Shared state (common cause)": "Estado compartido (causa común)",
    "Both: undetermined": "Ambos: indeterminado",
    "identity": "identidad",
    "Bell pair": "par de Bell",
    "classical confounder": "confusor clásico",
    "50% channel + 50% Bell": "50 % canal + 50 % Bell",
    "70% channel + 30% confounder": "70 % canal + 30 % confusor",
    "(b) Common cause": "(b) Causa común",
    "(c) Probabilistic mixture": "(c) Mezcla probabilística",
    "(d) Intervention do(A) on (c)": "(d) Intervención do(A) sobre (c)",
    r"$\mathcal{E}$ (prob. $1-p$)": r"$\mathcal{E}$ (prob. $1-p$)",
    r"A set to $\pm i$": r"A fijado en $\pm i$",
    "Causal graph": "Grafo causal",
    "B observed, given A = +1": "B observado, dado A = +1",
    "B under do(A = +)": "B bajo do(A = +)",
    r"Direct cause, $R_y(60^\circ)$": r"Causa directa, $R_y(60^\circ)$",
    r"Common cause, $\Phi^+$": r"Causa común, $\Phi^+$",
    "Classical confounder": "Confusor clásico",
    "centre (no dependence)": "centro (sin dependencia)",
    "Chain": "Cadena",
    r"Fork, $\Phi^+$": r"Bifurcación, $\Phi^+$",
    "Collider": "Colisionador",
    "Diamond (two paths)": "Diamante (dos caminos)",
    "paths": "caminos",
    "(a) Direct cause, observation (Z, Z)": "(a) Causa directa, observación (Z, Z)",
    "(b) Common cause (Bell), observation (Z, Z)": "(b) Causa común (Bell), observación (Z, Z)",
    "(c) Classical confounder, observation (Z, Z)": "(c) Confusor clásico, observación (Z, Z)",
    "(d) Classical confounder under do(A = +Z)": "(d) Confusor clásico bajo do(A = +Z)",
}


def tr(text):
    return ES.get(text, text) if LANG == "es" else text


def target(name):
    folder = ROOT / "book" / LANG / "figuras" / "cap116"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def node(ax, xy, text, latent=False):
    ax.add_patch(Circle(xy, 0.16, fc="white", ec="black", lw=1.5, ls="--" if latent else "-", zorder=2))
    ax.text(*xy, text, ha="center", va="center", fontsize=13, zorder=3)


def arrow(ax, a, b, label="", off=(0.0, 0.1)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.5,
                                 shrinkA=22, shrinkB=22, color="black", zorder=1))
    ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label,
            ha="center", va="center", fontsize=11)


def graphs():
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.6))
    A, B, R = (0.2, 0.35), (1.2, 0.35), (0.7, 1.05)
    titles = ["(a) Direct cause", "(b) Common cause",
              "(c) Probabilistic mixture", "(d) Intervention do(A) on (c)"]
    for ax, title in zip(axes.flat, titles):
        ax.set(xlim=(-0.15, 1.55), ylim=(0.0, 1.35), aspect="equal")
        ax.axis("off")
        ax.set_title(tr(title), fontsize=11)
        node(ax, A, "A")
        node(ax, B, "B")
    a, b, c, d = axes.flat
    arrow(a, A, B, r"$\mathcal{E}$")
    node(b, R, r"$\rho$", latent=True)
    arrow(b, R, A)
    arrow(b, R, B)
    for ax in (c, d):
        node(ax, R, r"$\rho$", latent=True)
        arrow(ax, R, B)
    arrow(c, R, A)
    arrow(c, A, B, tr(r"$\mathcal{E}$ (prob. $1-p$)"), (0.0, -0.12))
    arrow(d, A, B, tr(r"$\mathcal{E}$ (prob. $1-p$)"), (0.0, -0.12))
    d.plot([0.62 * A[0] + 0.38 * R[0], 0.38 * A[0] + 0.62 * R[0]],
           [0.62 * A[1] + 0.38 * R[1], 0.38 * A[1] + 0.62 * R[1]], color="0.6", lw=1.5, ls="--")
    d.text((A[0] + R[0]) / 2, (A[1] + R[1]) / 2, r"$\times$", fontsize=22, ha="center", va="center")
    d.text(0.2, 0.07, tr(r"A set to $\pm i$"), fontsize=10, ha="center")
    fig.tight_layout()
    fig.savefig(target("fig1_graphs.png"), dpi=220)
    plt.close(fig)


def bloch_data():
    """Vector de Bloch de B, exacto, para A en +X, +Y, +Z: (observado a=+1, bajo do(A))."""
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    I2 = np.eye(2)
    plus = [(I2 + s) / 2 for s in paulis]
    bloch = lambda rho: np.array([np.trace(rho @ s).real for s in paulis]) / np.trace(rho).real

    def ptrace_a(rho):
        return np.einsum("ijik->jk", rho.reshape(2, 2, 2, 2))

    th = np.pi / 3
    U = np.array([[np.cos(th / 2), -np.sin(th / 2)], [np.sin(th / 2), np.cos(th / 2)]])
    phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
    bell = np.outer(phi, phi)
    classical = np.diag([0.5, 0, 0, 0.5])
    out = {"direct": ([bloch(U @ P @ U.conj().T) for P in plus],) * 2}
    for name, rho in (("common", bell), ("classical", classical)):
        cond = [bloch(ptrace_a(np.kron(P, I2) @ rho @ np.kron(P, I2))) for P in plus]
        do = [bloch(ptrace_a(rho)) for _ in plus]  # do(A) descarta A: queda la marginal de B
        out[name] = (cond, do)
    return out


def sphere(ax, vectors, centre=True):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 13))
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.82", lw=0.4)
    for k, name in enumerate("xyz"):
        axis = np.zeros(3)
        axis[k] = 1.0
        ax.plot(*np.c_[-axis, axis], color="0.55", lw=0.7)
        ax.text(*(1.28 * axis), name, fontsize=9, ha="center", va="center")
    for vec, color, ls in zip(vectors, ("#0072B2", "#D55E00", "#009E73"), ("-", "--", "-.")):
        if np.linalg.norm(vec) > 1e-9:
            ax.quiver(0, 0, 0, *vec, color=color, lw=2.2, linestyle=ls, arrow_length_ratio=0.18)
    if centre and all(np.linalg.norm(vec) <= 1e-9 for vec in vectors):
        ax.scatter([0], [0], [0], color="black", s=45)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlim=(-0.85, 0.85), ylim=(-0.85, 0.85), zlim=(-0.85, 0.85))
    ax.view_init(elev=20, azim=30)
    ax.axis("off")


def bloch_graphs():
    data = bloch_data()
    rows = [("direct", r"Direct cause, $R_y(60^\circ)$"), ("common", r"Common cause, $\Phi^+$"),
            ("classical", "Classical confounder")]
    fig = plt.figure(figsize=(7.5, 7.8))
    heads = ["Causal graph", "B observed, given A = +1", "B under do(A = +)"]
    for x, head in zip((0.17, 0.50, 0.83), heads):
        fig.text(x, 0.975, tr(head), ha="center", fontsize=11)
    for r, (key, title) in enumerate(rows):
        y = 0.645 - 0.3 * r
        g = fig.add_axes((0.02, y, 0.3, 0.27))
        g.set(xlim=(-0.05, 1.45), ylim=(0.0, 1.4), aspect="equal")
        g.axis("off")
        g.set_title(tr(title), fontsize=10)
        A, B, R = (0.2, 0.35), (1.2, 0.35), (0.7, 1.05)
        node(g, A, "A")
        node(g, B, "B")
        if key == "direct":
            arrow(g, A, B)
        else:
            node(g, R, r"$\rho$" if key == "common" else "Z", latent=True)
            arrow(g, R, A)
            arrow(g, R, B)
        for c, vectors in enumerate(data[key]):
            sphere(fig.add_axes((0.35 + 0.33 * c, y, 0.3, 0.28), projection="3d"), vectors)
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=2.2, label=f"A = +{n}")
               for n, c, ls in zip("XYZ", ("#0072B2", "#D55E00", "#009E73"), ("-", "--", "-."))]
    handles.append(plt.Line2D([], [], color="black", marker="o", ls="", label=tr("centre (no dependence)")))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.savefig(target("fig3_bloch.png"), dpi=220)
    plt.close(fig)


def topology_vectors():
    """Vectores de Bloch exactos de las cuatro topologías (diseño del Colab metrics_ext)."""
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    bloch = lambda rho: np.array([np.trace(rho @ s).real for s in paulis])
    ry = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
    rz = lambda a: np.diag([np.exp(-1j * a / 2), np.exp(1j * a / 2)])
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    zero = np.diag([1.0, 0.0])
    act = lambda U, rho: U @ rho @ U.conj().T

    # cadena: B = E1(A), C = E2(B) con despolarización
    a = act(ry(0.7), zero)
    b = act(ry(0.7), a)
    c = 0.45 * act(ry(1.1), b) + 0.55 * np.eye(2) / 2
    chain = [("A", bloch(a)), ("B", bloch(b)), ("C", bloch(c))]
    # bifurcación: marginales de Phi+
    fork = [("A = B", np.zeros(3))]
    # colisionador: C toma al azar el estado de uno de sus dos padres
    a, b = act(ry(0.9), zero), act(ry(1.6), zero)
    collider = [("A", bloch(a)), ("B", bloch(b)), ("C", bloch((a + b) / 2))]
    # diamante: dos caminos de un interferómetro, H Rz(phi) H
    diamond = [("paths", bloch(act(H, zero))),
               (r"C ($\varphi=0$)", bloch(act(H @ rz(0) @ H, zero))),
               (r"C ($\varphi=\pi$)", bloch(act(H @ rz(np.pi) @ H, zero)))]
    return chain, fork, collider, diamond


def dag(ax, nodes, edges):
    ax.set(xlim=(-0.3, 2.3), ylim=(-0.3, 1.3), aspect="equal")
    ax.axis("off")
    for name, xy in nodes.items():
        node(ax, xy, name, latent=name == r"$\rho$")
    for a, b in edges:
        ax.add_patch(FancyArrowPatch(nodes[a], nodes[b], arrowstyle="-|>", mutation_scale=11, lw=1.3,
                                     shrinkA=10, shrinkB=10, color="black", zorder=1))


def topologies():
    line = {"A": (0.0, 0.5), "B": (1.0, 0.5), "C": (2.0, 0.5)}
    graphs_ = [
        ("Chain", line, [("A", "B"), ("B", "C")]),
        (r"Fork, $\Phi^+$", {"A": (0.3, 0.1), r"$\rho$": (1.0, 0.9), "B": (1.7, 0.1)},
         [(r"$\rho$", "A"), (r"$\rho$", "B")]),
        ("Collider", {"A": (0.3, 0.9), "C": (1.0, 0.1), "B": (1.7, 0.9)}, [("A", "C"), ("B", "C")]),
        ("Diamond (two paths)", {"A": (0.15, 0.5), "B1": (1.0, 1.0), "B2": (1.0, 0.0), "C": (1.85, 0.5)},
         [("A", "B1"), ("A", "B2"), ("B1", "C"), ("B2", "C")]),
    ]
    colors = ("#009E73", "#D55E00", "#0072B2")
    fig = plt.figure(figsize=(7.5, 7.0))
    for i, ((title, nodes, edges), vectors) in enumerate(zip(graphs_, topology_vectors())):
        col, row = i % 2, i // 2
        x0, y0 = 0.02 + 0.5 * col, 0.5 - 0.5 * row
        g = fig.add_axes((x0, y0 + 0.01, 0.46, 0.14))
        dag(g, nodes, edges)
        ax = fig.add_axes((x0 + 0.05, y0 + 0.15, 0.36, 0.30), projection="3d")
        ax.set_title(tr(title), fontsize=11)
        sphere(ax, [], centre=title.startswith("Fork"))
        for (name, vec), color in zip(vectors, colors):
            if np.linalg.norm(vec) > 1e-9:
                ax.quiver(0, 0, 0, *vec, color=color, lw=2.0, arrow_length_ratio=0.18)
            offset = np.array([0, 0.35 if abs(vec[2]) > 0.99 else 0, 0.12])
            ax.text(*(1.12 * vec + offset), tr(name), color=color, fontsize=10, fontweight="bold")
    fig.savefig(target("fig4_topologies.png"), dpi=220)
    plt.close(fig)


def split_nodes():
    """Grafos cuánticos de nodo dividido: cada nodo tiene entrada y salida."""
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.6))

    def box(ax, x, y, text, dashed=False):
        ax.add_patch(plt.Rectangle((x - 0.42, y - 0.24), 0.84, 0.48, fc="white", ec="black", lw=1.4,
                                   ls="--" if dashed else "-", zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=10, zorder=3)

    def wire(ax, a, b, text="", color="black"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.6,
                                     color=color, shrinkA=0, shrinkB=0, zorder=1))
        if text:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.17, text, ha="center", fontsize=10, color=color)

    titles = ("(a) Direct cause: channel", "(b) Common cause: shared state", "(c) Intervention do(A)")
    formulas = (r"$W=\rho_{A_{in}}\otimes J^{\mathcal{E}}_{A_{out}B_{in}}\otimes I_{B_{out}}$",
                r"$W=\rho_{A_{in}B_{in}}\otimes I_{A_{out}B_{out}}$",
                r"$\rho_B=\mathrm{Tr}_{A_{out}}[J^{\mathcal{E}}(\sigma^{T}\otimes I)]$")
    for ax, title, formula in zip(axes, titles, formulas):
        ax.set(xlim=(-0.2, 8.2), ylim=(-0.65, 1.55))
        ax.axis("off")
        ax.set_title(tr(title), fontsize=11, loc="left")
        for x, name in ((2.0, "A"), (5.6, "B")):
            ax.add_patch(plt.Rectangle((x - 0.55, -0.12), 2.1, 0.82, fc="#f0f0f0", ec="none", zorder=0))
            ax.text(x + 0.5, -0.33, name, ha="center", fontsize=11, fontweight="bold")
        box(ax, 2.0, 0.3, r"$A_{in}$")
        box(ax, 3.0, 0.3, r"$A_{out}$")
        box(ax, 5.6, 0.3, r"$B_{in}$")
        box(ax, 6.6, 0.3, r"$B_{out}$")
        ax.text(4.0, -0.58, formula, ha="center", fontsize=10)

    ax = axes[0]
    box(ax, 0.4, 0.3, r"$\rho$", True)
    wire(ax, (0.82, 0.3), (1.58, 0.3))
    wire(ax, (3.42, 0.3), (5.18, 0.3), r"$\mathcal{E}$", "#0072B2")
    ax = axes[1]
    box(ax, 4.0, 1.2, r"$\rho_{AB}$", True)
    wire(ax, (3.58, 1.15), (2.0, 0.55), color="#D55E00")
    wire(ax, (4.42, 1.15), (5.6, 0.55), color="#D55E00")
    ax = axes[2]
    wire(ax, (3.42, 0.3), (5.18, 0.3), r"$\mathcal{E}$", "#0072B2")
    box(ax, 3.0, 1.2, r"$\sigma$")
    wire(ax, (3.0, 0.96), (3.0, 0.55))
    ax.text(3.6, 1.2, tr("prepare"), va="center", fontsize=9)
    ax.plot([1.75, 2.25], [0.08, 0.52], color="#D55E00", lw=2.5, zorder=4)
    ax.text(1.15, 0.3, tr("discarded"), ha="right", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(target("fig5_split_nodes.png"), dpi=220)
    plt.close(fig)


def tetrahedra():
    """Geometría de los valores singulares con signo de C (Kübler y Braun, 2018)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from cqi_cap116 import canonical_t

    channel = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    octa = [[(a, 0, 0), (0, b, 0), (0, 0, c)] for a in (1, -1) for b in (1, -1) for c in (1, -1)]
    fig = plt.figure(figsize=(7.5, 6.6))
    ax = fig.add_subplot(projection="3d")
    for verts, color, label in ((channel, "#0072B2", "Channel (direct cause)"),
                                (-channel, "#D55E00", "Shared state (common cause)")):
        ax.add_collection3d(Poly3DCollection([verts[list(f)] for f in faces], fc=color, alpha=0.07,
                                             ec=color, lw=1.2))
        ax.plot([], [], color=color, lw=3, label=tr(label))
    ax.add_collection3d(Poly3DCollection(octa, fc="#777777", alpha=0.25, ec="#555555", lw=0.6))
    ax.plot([], [], color="#777777", lw=6, alpha=0.5, label=tr("Both: undetermined"))

    bell, zz, one = np.diag([1.0, -1, 1]), np.diag([0.0, 0, 1]), np.eye(3)
    points = (("identity", one, "o"), ("Bell pair", bell, "s"), ("classical confounder", zz, "^"),
              ("50% channel + 50% Bell", 0.5 * one + 0.5 * bell, "X"),
              ("70% channel + 30% confounder", 0.7 * one + 0.3 * zz, "*"))
    for label, c, marker in points:
        t = canonical_t(c)
        ax.scatter(*t, marker=marker, s=130 if marker == "*" else 70, color="black", depthshade=False,
                   label=f"{tr(label)}  ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f})")
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xlabel="$t_1$", ylabel="$t_2$", zlabel="$t_3$")
    ax.set(xticks=(-1, 0, 1), yticks=(-1, 0, 1), zticks=(-1, 0, 1))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.5, frameon=False)
    fig.subplots_adjust(left=0, right=1, top=1.02, bottom=0.17)
    fig.savefig(target("fig6_tetrahedra.png"), dpi=220)
    plt.close(fig)


def circuits():
    from cap116_aer import GATES, classical_obs, common_do, common_obs, direct_obs
    panels = [("(a) Direct cause, observation (Z, Z)", direct_obs("Z", "Z", "ry60")),
              ("(b) Common cause (Bell), observation (Z, Z)", common_obs("Z", "Z")),
              ("(c) Classical confounder, observation (Z, Z)", classical_obs("Z", "Z")),
              ("(d) Classical confounder under do(A = +Z)", common_do(1, "Z", "Z", classical=True))]
    assert "ry60" in GATES
    fig, axes = plt.subplots(4, 1, figsize=(7.5, 9.5), gridspec_kw={"height_ratios": [2, 2, 2.6, 2.6]})
    for ax, (title, qc) in zip(axes, panels):
        qc.draw("mpl", ax=ax, style="bw")
        ax.set_title(tr(title), fontsize=11)
    fig.tight_layout()
    fig.savefig(target("fig2_circuits.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    for LANG in ("en", "es"):
        graphs()
        bloch_graphs()
        topologies()
        circuits()
        split_nodes()
        tetrahedra()
