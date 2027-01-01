# CompositePF

Anisotropic phase-field fracture of fibre-reinforced laminae and laminates with an eight-node finite element.
The program belongs to the article

> A. A. Lone and R. T. Durai Prabhakaran, *Anisotropic phase-field fracture of fibre-reinforced laminae and laminates: directional toughness,
> equilibrium crack growth and comparison with experiments*, manuscript prepared for Mechanics of Advanced Materials and Structures (2027).

It is written in Python and uses only NumPy, SciPy and Matplotlib. Units are N, mm and MPa.

## Use

```
python -m pip install -r requirements.txt
python verify.py                         checks of the program (a few minutes)
python run_benchmark.py                  menu with the 52 cases
python run_benchmark.py lamina_30        all load steps of one case
python run_benchmark.py lamina_30 5      the first 5 load steps
python run_benchmark.py stored lamina_30 figures of the stored result, without a calculation
python sharp_crack.py                    crack across or along the fibres, fibres along the load (Fig. 18a)
python crack_direction.py                direction of a sharp crack and lower bounds on beta (Fig. 18b, Table 6)
```

On Windows use `py` instead of `python`. Results are written to `results/<case>`. A stopped calculation continues from
its last step.

## Files

| File | Content |
|---|---|
| `material.py` | stiffness, crack tensor, degradation, penalty, decompositions of the energy |
| `element.py` | shape functions, element residual, tangent and energies |
| `assembly.py` | global residual and tangent |
| `solver.py` | Newton's method and one load increment |
| `crack_growth.py` | controlled crack growth |
| `joined_models.py` | half plate with rotational symmetry; cracking ply bonded to elastic plies |
| `specimens.py` | material constants and boundary conditions of all cases |
| `run_benchmark.py`, `figures.py` | main program and figures |
| `verify.py` | checks of the element and of stored results |
| `sharp_crack.py`, `crack_direction.py`, `figure_bounds.py` | sharp-crack calculations of Section 6.2 and their figure |
| `data/*.npz` | mesh, fibre angles, load steps and stored result of each case |
| `data/*.csv` | results of the sharp-crack calculations, for the tested ply (48 x 150 mm) and the calculated plate (25 x 48 mm) |

Equation, section and table numbers in the comments refer to the article.

## What is not included

The cases are the main calculations of the article. The coarser and finer meshes of the mesh studies, the one-pass
calculations of Section 5.2, the regularisation lengths other than 0.015 mm in Section 6.1 and the comparison with
FEniCSx are not part of the stored data.

## Licence

BSD 3-Clause, see `LICENSE`.

## Funding

The work was supported by the Indian Space Research Organisation (ISRO), grant no. DS 2B-13012(2)/56/2023-Sec.2.

Contact: Altaf Ahmad Lone, iameltaf@gmail.com
