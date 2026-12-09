"""Shared font settings so every figure is typeset in the paper's own fonts.

Text is rendered by LaTeX with the same font packages as main.tex.  If the
paper's font packages change, change PREAMBLE here to match and rerun the
plotting scripts.
"""
import matplotlib.pyplot as plt

# Must match the font packages loaded in main.tex.
PREAMBLE = r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}"


def use_paper_fonts():
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": PREAMBLE,
        "font.family": "serif",
    })
