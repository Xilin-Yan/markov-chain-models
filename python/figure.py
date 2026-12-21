"""Generate the posterior comparison in the README from the seeded run."""

from math import exp, pi, sqrt
from pathlib import Path

from sampler import fit, simulate


def render(result):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 333" '
           'width="1020" height="333" role="img" aria-labelledby="title desc">',
           '<title id="title">Sampled and analytic posterior densities</title>',
           '<desc id="desc">Three histograms of saved Metropolis draws with the '
           'corresponding exact Gaussian densities on a common vertical scale.</desc>',
           '<rect width="1020" height="333" fill="#f7fafb"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#153042">']

    def label(x, y, text, size=14, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                   f'font-weight="{weight}" font-size="{size}">{text}</text>')

    label(25, 36, "Posterior density", 23, weight=700)
    svg.append('<rect x="580" y="21" width="22" height="14" fill="#66bdaf"/>')
    label(610, 34, f"Metropolis · {len(result.draws)} draws", 16)
    svg.append('<path d="M821 28h28" stroke="#193d65" stroke-width="3"/>')
    label(858, 34, "Exact density", 16)

    for j, samples in enumerate(zip(*result.draws)):
        mu, sd = result.exact_mean[j], result.exact_sd[j]
        left, bottom, width, height = 46 + 331*j, 255, 285, 163
        low, high = mu - 4*sd, mu + 4*sd
        bins = 26
        step = (high - low) / bins
        counts = [0] * bins
        for x in samples:
            if low <= x < high:
                counts[int((x - low) / step)] += 1
        label(left, 76, f"Series {j + 1}", 17, weight=700)
        label(left + width, 76, f"Mean {sum(samples)/len(samples):.4f}", 15, "end")
        for tick in (0, 5, 10, 15):
            y = bottom - height * tick / 18
            svg.append(f'<path d="M{left} {y}h{width}" stroke="#ccdadf"/>')
            label(left - 9, y + 4, tick, 12, "end")
        for i, n in enumerate(counts):
            h = height * n / (len(samples) * step) / 18
            x = left + i * width / bins
            svg.append(f'<rect x="{x:.2f}" y="{bottom-h:.2f}" width="{width/bins-1:.2f}" '
                       f'height="{h:.2f}" fill="#66bdaf"/>')
        points = []
        for i in range(121):
            z = 8*i/120 - 4
            y = bottom - height * exp(-z*z/2) / (sqrt(2*pi) * sd * 16)
            points.append(f"{left+width*i/120:.2f},{y:.2f}")
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" '
                   'stroke="#193d65" stroke-width="2.8"/>')
        for i in range(5):
            label(left + width*i/4, 277, f"{low+(high-low)*i/4:.2f}", 13, "middle")
    label(510, 312, "Persistence coefficient", 16, "middle")
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "docs" / "posterior.svg"
    target.write_text(render(fit(simulate())), encoding="utf-8")
