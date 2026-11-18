# atom-cavity-link-invdes

Code and data for

> N. Morrison, I. Christen, R. Jiang, M. Hu, X. He, A. Suleymanzade, and E. Y. Ma,
> "Inverse design of a nanophotonic atom–cavity interface for photonic entanglement links" (2026).

The repository is private until the manuscript is submitted and is being populated. It will contain:

| Folder | Contents |
| --- | --- |
| `src/` | optimization code: geometry, cavity and tweezer FDTD simulations, objective, L-BFGS optimizer |
| `designs/` | geometry of designs A–F, the hand-tuned cavities, the uncut cavity, and the designs started from it (A′–F′) |
| `data/` | optimization logs, visibility–rate curves, etch-bias corners, and the field data behind the figures |
| `paper/` | scripts that produce the figures and tables of the paper and its supplement from `data/` |

The FDTD solver is [fdtdx](https://github.com/ymahlau/fdtdx); the version used is pinned in the installation instructions.

## License

MIT (see `LICENSE`).
