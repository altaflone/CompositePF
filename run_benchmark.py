"""Run one specimen of the article and compare it with the stored result.

    python run_benchmark.py                      menu
    python run_benchmark.py lamina_30            all load steps
    python run_benchmark.py lamina_30 5          the first 5 load steps
    python run_benchmark.py mesh lamina_30       mesh and boundary conditions only
    python run_benchmark.py stored lamina_30     figures of the stored result, without a calculation

The output is written to the folder results/<name>:
    mesh.png                     mesh, supports, load and an enlarged part
    nodes.csv, elements.csv      nodal coordinates, node numbers and fibre angles
    load_curve.csv, .png         displacement and force of every load step
    crack.png                    phase field of the last step
A calculation that was stopped continues from its last step.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

import numpy as np

import figures
from crack_growth import CrackGrowth
from solver import load_step
from specimens import CASES, build

HERE = Path(__file__).resolve().parent


def read_data(name):
    if name not in CASES:
        sys.exit(f"There is no case {name}. Run the program without arguments for the list.")
    return np.load(HERE / "data" / f"{name}.npz")


def output_folder(name):
    folder = HERE / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def show_mesh(name, data):
    """Print the size of the mesh, write it to text files and draw it."""
    folder = output_folder(name)
    _, title, material, _ = CASES[name]
    nodes, elements = data["nodes"], data["elements"]
    model, fixed, _, v, _ = build(name, data)
    if hasattr(model, "replaced"):
        fixed = np.setdiff1d(fixed, model.replaced)       # linked to other nodes, not supported
    size = figures.element_sizes(nodes, elements)

    print(title)
    print(f"  {len(elements)} eight-node elements, {len(nodes)} nodes, {3 * len(nodes)} unknowns")
    print(f"  element width from {size.min():.4f} to {size.max():.3f} mm, length scale l = {material['l']} mm")

    number = np.arange(1, len(nodes) + 1)
    np.savetxt(folder / "nodes.csv", np.column_stack((number, nodes)), delimiter=",",
               fmt=["%d", "%.8f", "%.8f"], header="node,x_mm,y_mm", comments="")
    number = np.arange(1, len(elements) + 1)
    np.savetxt(folder / "elements.csv", np.column_stack((number, elements + 1, data["angles"])), delimiter=",",
               fmt=["%d"] * 9 + ["%g"], header="element,n1,n2,n3,n4,n5,n6,n7,n8,fibre_angle_deg", comments="")
    figures.mesh(folder / "mesh.png", name, title, nodes, elements, fixed, v, material["l"])


def run(name, steps=None):
    """Calculate the load steps of one specimen."""
    data = read_data(name)
    folder = output_folder(name)
    show_mesh(name, data)

    model, fixed, free, v, factor = build(name, data)
    stored_u, stored_F = data["displacement"], data["reaction"]
    growth = None
    q = np.zeros(model.n)
    if "energy" in data:                                  # the crack energy of each step is prescribed
        growth = CrackGrowth(model, free, v)
        q = data["start"].astype(float)

    curve = []
    if (folder / "last_step.npz").exists():
        saved = np.load(folder / "last_step.npz")
        q, curve = saved["q"], saved["curve"].tolist()

    last = len(stored_u) if steps is None else min(steps, len(stored_u))
    print("\n step         u          F     stored u   stored F    largest d   time (s)")
    for i in range(len(curve), last):
        start = time.time()
        if growth is None:
            u = stored_u[i]
            ratio = u / stored_u[i - 1] if i > 0 else 1.0
            q, R, energy = load_step(model, q, fixed, u * v[fixed], free, ratio)
        else:
            result = growth.step(q, data["energy"][i] - growth.crack_energy(q)[0])
            if result is None:
                sys.exit("The step did not converge.")
            q, R, energy = result
            loaded = np.flatnonzero(v)[0]
            u = q[loaded] / v[loaded]
        F = factor * (R @ v)                              # reaction

        curve.append([u, F])
        np.savez_compressed(folder / "last_step.npz", q=q, curve=np.array(curve))
        print(f"{i + 1:5d} {u:11.6f} {F:10.3f} {stored_u[i]:11.6f} {stored_F[i]:10.3f}"
              f" {q[2::3].max():11.4f} {time.time() - start:9.1f}", flush=True)

    if hasattr(model, "nodal_values"):
        q = model.nodal_values(q)
    write_results(name, data, np.array(curve), q[2::3], "calculated")


def write_results(name, data, curve, d, label):
    folder = output_folder(name)
    labels = ("Strain", "Mean stress (MPa)") if name.startswith("ply") else ("Displacement (mm)", "Force (N)")
    np.savetxt(folder / "load_curve.csv", curve, delimiter=",", fmt="%.8g",
               header=",".join(labels).replace(" ", "_"), comments="")
    stored = np.column_stack((data["displacement"], data["reaction"]))
    figures.load_curve(folder / "load_curve.png", CASES[name][1], curve, stored, labels)
    figures.crack(folder / "crack.png", f"{CASES[name][1]}, {label}", data["nodes"], data["elements"], d)
    print(f"\nThe figures and tables are in {folder}")


def show_stored(name):
    data = read_data(name)
    show_mesh(name, data)
    curve = np.column_stack((data["displacement"], data["reaction"]))
    write_results(name, data, curve, data["phase_field"].astype(float), "stored result")


def menu():
    names = list(CASES)
    print("  No.  Section  Specimen")
    for i, name in enumerate(names):
        print(f"{i + 1:5d} {CASES[name][0]:>8s}  {CASES[name][1]}   [{name}]")
    answer = input("\nNumber of the case: ").strip()
    if not answer.isdigit() or not 1 <= int(answer) <= len(names):
        sys.exit("Please give a number from the list.")
    name = names[int(answer) - 1]
    print("1  mesh and boundary conditions only\n2  figures of the stored result\n3  calculation")
    choice = input("Choice: ").strip()
    if choice == "1":
        show_mesh(name, read_data(name))
        print(f"\nThe figure and tables are in {output_folder(name)}")
    elif choice == "2":
        show_stored(name)
    elif choice == "3":
        total = len(read_data(name)["displacement"])
        steps = input(f"Number of load steps (Enter = all {total}): ").strip()
        run(name, int(steps) if steps.isdigit() else None)


if __name__ == "__main__":
    words = sys.argv[1:]
    if not words:
        menu()
    elif words[0] == "mesh" and len(words) > 1:
        show_mesh(words[1], read_data(words[1]))
    elif words[0] == "stored" and len(words) > 1:
        show_stored(words[1])
    else:
        run(words[0], int(words[1]) if len(words) > 1 else None)
