# DC-to-SFQ converter design

Design a three-junction DC-to-single-flux-quantum input cell. Choose a junction ratio and an input inductance, solve for the bias and the other inductors, then check whether a finite pulse propagates through a loaded output. The static search ranks candidates before the expensive transient and process sweeps.

**Start with [one static design](#solve-one-design)** or open the [static notebook](notebooks/dcsfq_energy_matched_ell_solve_example.ipynb). The [design note](docs/dcsfq_design_note.pdf) includes the circuit, derivation, failure checks and a worked comparison with an archived transient. Its [LaTeX source](docs/dcsfq_design_note.tex) contains the figures.

## Install

Use Python 3.11 or 3.12 in a fresh environment. Run these commands from the checkout on macOS or Linux. If you already have a dedicated Conda environment, activate it and start at the pip commands.

```bash
git clone https://github.com/appwagner/dcsfq-design.git
cd dcsfq-design
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebook]"
python -c "import dcsfq_design_flow as d, dcsfq_dynamic_flow as t, dcsfq_wrspice_flow as w; print(d.__file__, t.__file__, w.__file__)"
python -m jupyterlab
```

For scripts alone, use `python -m pip install -e .`. A regular `python -m pip install .` also works. The distribution is `dcsfq-design`. The three original module names remain importable from any working directory. The notebooks and design note stay in the checkout. With an editable install, the printed paths should point into [src/](src). Restart the kernel after installing or switching checkouts and remove old copies of the modules next to personal notebooks if they shadow the install.

The base install includes NumPy, SciPy, pandas and Matplotlib. The `notebook` extra adds JupyterLab, a Python kernel, progress widgets and PyArrow for Parquet. **Static synthesis, Python dynamics and netlist previews run without WRspice.**

### Live WRspice setup

1. Install the **WRspice executable** following the platform instructions in [Whiteley Research XicTools](https://github.com/wrcad/xictools). The Xic layout editor is optional. Locate the executable with `command -v wrspice` or use its absolute path.
2. Install [BBN-Q/Adapt](https://github.com/BBN-Q/Adapt) and [BBN-Q/pyWRspice](https://github.com/BBN-Q/pyWRspice) in the same Python environment. The wrapper imports `adapt.refine`. Its setup script imports NumPy during the build, so install the prerequisites first. These commands require Git.

```bash
python -m pip install -e ".[notebook,wrspice]"
python -m pip install "git+https://github.com/BBN-Q/Adapt.git"
python -m pip install --no-build-isolation "git+https://github.com/BBN-Q/pyWRspice.git"
export WRSPICE_COMMAND="$(command -v wrspice || echo /usr/local/xictools/bin/wrspice)"
python -c "import os; from pyWRspice import simulation; print(simulation.__file__); assert os.access(os.environ['WRSPICE_COMMAND'], os.X_OK)"
python -m jupyterlab
```

The `wrspice` extra supplies build tools and constrains NumPy to `>=2.0,<2.3`. This project uses [`numpy.trapezoid`](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html) and the BBN-Q binary reader uses [binary `fromstring`, removed in NumPy 2.3](https://numpy.org/doc/stable/release/2.3.0-notes.html). The executable and both BBN-Q projects are separate installs.

Set `WRSPICE_COMMAND` before launching Jupyter if WRspice is elsewhere. For a source checkout of the wrapper, set `PYWRSPICE_PATH` to the directory **containing** `pyWRspice/simulation.py`. The notebooks read these variables. For direct Python calls pass `wrspice_command=` and, if needed, `pywrspice_path=`. Use paths without spaces because the wrapper splits its batch command on spaces.

## Solve one design

The example uses the same design as the live notebook with a smaller search grid for a quick check.

```python
import dcsfq_design_flow as dc
import dcsfq_wrspice_flow as wr

result = dc.solve_and_check_energy_matched_dcsfq_design(
    alpha=0.65, ell_s=1.25, n_grid_forbidden=3, n_energy_grid=51, n_match_scan=25,
)
if not result["passes_filter"]:
    raise RuntimeError(result["fail_reason"])
print(result["ell_total"], result["eta_b"], result["eta_i_switch"])

row = dc.add_bias_margin_to_design_result(
    result, n_bias=21, n_grid_forbidden=3, n_energy_grid=51,
)
if not row["margin_found"]:
    raise RuntimeError("Inspect the bias scan before rendering a deck.")
design = wr.design_from_margin_row(row, j1_diameter_um=1.0)
process = wr.ProcessModel.mitll_sfq5ee(beta_c=1.0, omega=1 / design.alpha)
print(design.ic_ref_a(process) * 1e6, design.l_values_h(process))
print(wr.render_dcsfq_netlist(
    design, process=process, bias_scale=1.0,
    timing=wr.CircuitTiming(input_period_s=1e-9),
    iin_a=1.25 * design.input_threshold_a(process),
))
```

Expect approximately `1.712943  1.825844  1.413131` for total normalized inductance, bias and switching input. A 1 µm **diameter** J1 gives 78.54 µA at 100 µA/µm². Inductances in the dictionary are in henries. The 1 ns period keeps the second pulse outside the 220 ps preview. The live notebook uses a longer pulse and a 340 ps window. The deck retains an `{output_file}` placeholder for pyWRspice. Rendering it launches no simulator.

## Design flow

1. **Set the idle state.** Normalize current to $I_{c1}$ and inductance to $\ell=2\pi I_{c1}L/\Phi_0$. Choose $\alpha=I_{c1}/I_{c2}$ and $\ell_s$. At zero input set $\phi_1=\phi_3=\pi/4$. Current balance fixes the bias and flux balance fixes the split of $\ell_1+\ell_2$. With one junction process, J2 has $1/\alpha$ times the area of J1.
2. **Match two thresholds.** The static solver varies total inductance until the input at $\phi_1=\pi/2$ equals the input at $\Delta U=2$ in units of $I_{c1}\Phi_0/(2\pi)$. It checks selected competing winding states at zero input and at the larger of the two thresholds. Inspect `passes_filter` and `fail_reason` before using a solution.
3. **Rank fixed circuits.** Sweep bias with the physical design held fixed. The score `F_merit` is $(\Delta\eta_b)^2/(\eta_b\,\eta_{i,\mathrm{switch}})$. A wide feasible interval raises the score. High bias and high input current lower it. Refine the leading candidates and check whether a scan endpoint limits the reported width.
4. **Check motion and transmission.** The Python RCSJ model screens damping by counting phase advances in the three-junction core. WRspice adds finite source impedances, shunt inductance, pulse edges and a two-junction Josephson transmission line (JTL). The live test checks J3 and both JTL junctions. A static pass alone gives no pulse-count or yield guarantee.

## Notebooks

Run each in a fresh kernel. The order below is a reading guide. Each notebook can start independently.

| Notebook | What to run | Output relative to the kernel working directory |
| --- | --- | --- |
| [Static synthesis](notebooks/dcsfq_energy_matched_ell_solve_example.ipynb) | Solve one point, then run regular and adaptive searches, rank by merit and refine the top candidates. | `dcsfq_results/*.csv` |
| [Ramp dynamics](notebooks/dcsfq_dynamic_example.ipynb) | Use a fixed inductance, ramp and hold the input, inspect phase slips and sweep $\beta_c,\Omega$. The initial example exhibits repeated slips. | `dcsfq_dynamic_ramp_*.csv` |
| [Interactive WRspice checks](notebooks/dcsfq_wrspice_interactive_usage.ipynb) | Sections 1–6 convert a design, preview the deck and test adaptive sampling on a toy band. Sections 7–9 use WRspice for a waveform, nominal margin and optional yield. | In-memory tables and plots |
| [Live operating maps](notebooks/dcsfq_wrspice_live_workflow.ipynb) | Solve or select a design, inspect the threshold and deck, then run a real transient, maps, Monte Carlo and pulse-width studies. | `wrspice_operating_map_results/*.parquet` |

**Passing a table between notebooks.** The live notebook defaults to one local solve. To use the static export, set `MARGIN_DF_PATH = Path("dcsfq_results/fom_refined_top_designs.csv")` when both kernels start in `notebooks/`. The file retains all rows. Only the selected leaders have had their margins recomputed. Check `passes_filter` and `margin_found`, then rank by `F_merit`. Supply `alpha`, `ell_s`, `ell_1`, `ell_2`, `eta_b`, `eta_i_switch` (or `eta_i_threshold`) and `eta_b_min`/`eta_b_max` or equivalent bias scales. An unprocessed static sweep lacks these margins.

**Start small.** Several cells request ten workers. Reduce `n_workers`, `margin_n_workers` or `WORKERS` for your machine. Guard multiprocessing calls in scripts with `if __name__ == "__main__":`. Run the single transient and check `failure_reasons` and `stage_summary` before launching maps. The default fixed Monte Carlo grid alone requests 10 × 10 × 100 = 10,000 simulations. With `fail_on_error=False`, inspect the detailed rows for simulator errors before interpreting a low pass fraction.

## Reading the results

- [Static solver](src/dcsfq_design_flow.py) reports a sampled bias interval. A passing first or last grid point leaves that edge unresolved.
- [Dynamic solver](src/dcsfq_dynamic_flow.py) reports net and maximum positive phase advances relative to the ramp start. `single_sfq_J1_only` checks J1 and settling. `single_sfq_strict` also checks all three junctions and the final phase target.
- [WRspice bridge](src/dcsfq_wrspice_flow.py) distinguishes a two-sided threshold test from an output map. The interactive margin checks quiet and transmitting inputs. The live maps use `expected_pulse_mode="always"` and count successful transmission at each commanded input. Report the process model, timing, sample count and random seed with any simulated probability. Plot the sampled points before relying on interpolation.

The [original live notebook with stored results](https://github.com/appwagner/dcsfq-design/blob/8c4f1a8bfb67d33895e7bb59e6b3d8aa34ebc250/dcsfq_wrspice_live_workflow.ipynb) preserves the historical waveforms and maps. To rebuild the note, run `latexmk -pdf dcsfq_design_note.tex` in [docs/](docs) with a TeX Live installation including TikZ and the standard AMS packages.

[MIT license](LICENSE)
