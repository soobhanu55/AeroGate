# AeroGate

A dropped tool or a hailstone can leave a tiny dent in a carbon fibre part and a much larger damaged area inside. AeroGate reads a 3D scan of the surface, estimates the hidden damage and gives one of three answers:

- **Release**: even the careful upper estimate is below the size limit.
- **Hold**: even the lowest likely value is above the limit.
- **Ultrasound**: the surface alone cannot decide, or the part looks unlike anything the model has learned from.

**[Try it: aerogate-inspect.vercel.app](https://aerogate-inspect.vercel.app)**

![The inspector page with a dent of 0.17 mm and the damage below it](docs/page.png)

The website runs the model in the browser. There is no server, and a scan never leaves the computer.

**This is a research demo. It is not certified, it has never seen a real aircraft part, and the size limit is a test value you set yourself. Real limits come from the repair manual.**

## Results

215 impacted test plates. Parts hit in the same way always stay on the same side of a split, so the model is tested only on impacts it has never seen. It is never told what hit the part or how hard.

**201 plates, new impact conditions, size limit 300 mm²**

| | |
|---|---|
| Too damaged | 76 |
| Released by mistake | 0 |
| Good parts that could skip ultrasound | 58% |
| Same, with a plain rule on dent depth and plate type | 36% |
| Average error of the estimate | 51 mm² (repeats of the same impact differ by 47) |

With a stricter limit of 130 mm² it released 1 of 142 too-damaged parts by mistake in two of three rounds.

**Harder tests**

| Never seen before | Released by mistake | Good parts released |
|---|---|---|
| Shape of the object that hit | 0 | 28 to 45% |
| Type of plate | 0 | 14 to 29% |

**A new type of plate**

14 larger plates from another test standard have the same dents but much less damage inside, so the estimates were far too high. A few reference plates of the new type, checked by ultrasound first, correct that. The doubt about the correction is added to the range. Averages over 500 random choices, limit 300 mm²:

| Reference plates | Average error | Released by mistake | Good parts released |
|---|---|---|---|
| 0 | 244 mm² | 0% | 40% |
| 1 | 78 mm² | 0% | 66% |
| 2 | 60 mm² | 0% | 71% |
| 4 | 52 mm² | 0% | 76% |

This is one new type with 14 plates, only 4 of them too damaged, so it is a promising result and not a proof.

**A neural network instead?** `network.py` trains a small PyTorch network on the whole surface, with the same splits:

| Average error (mm²) | Gaussian process | Neural network | Average of both |
|---|---|---|---|
| New impact | 51 | 52 | 49 |
| New impactor shape | 68 | 77 | 56 |
| New plate type | 63 | 73 | 61 |
| Larger plates, no references | 244 | 244 | 243 |

It does not beat the simpler model on its own. The average of both helps most with new impactor shapes. The website keeps the Gaussian process because it also says how sure it is, and it runs in a few lines of JavaScript.

**The model on the website** learned from 163 plates. The other 38 (12 impact conditions, drawn at random) were kept out: average error 46 mm², and 1 of 27 too-damaged parts released at the 130 limit, none at 200, 300 or 500. The method was chosen earlier with all 201 plates, so this is a check of the final model, not a fully independent test.

## How it works

1. `measure.py` reads the true damage area from the ultrasound pictures, by colour.
2. `features.py` turns each surface scan into a few physical numbers: depth, raised edge, volume, slope and the height profile around the hit.
3. `model.py` estimates the damage with a Gaussian process. The range around it comes from errors on parts it had not seen (conformal prediction). Parts too far from the training data get no opinion.
4. `compare.py`, `evaluate.py` and `network.py` run the tests above. `train.py` builds the final model for the website.
5. `site/judge.js` is the same calculation in JavaScript. A test checks that it matches Python on all 15 demo parts.

## Run it

```
python -m http.server --directory site
npm test
```

To rebuild from the raw data, download the five sets below, put the averaged scans in `data/`, then run `measure.py`, `features.py`, `evaluate.py` and `train.py`. You need numpy, scipy, pandas, scikit-learn and opencv, and PyTorch for `network.py`.

## Known limits

- Flat plates of 8, 16 or 24 layers, made and tested in one laboratory.
- The damage areas were read automatically from picture colours and checked by eye. They are not official measurements.
- One plate (C24-25) is left out because its ultrasound picture has a scan error.
- Flat objects leave almost no mark. The damage under them was small in these tests, which proves little about harder hits.

## Data and earlier work

Test plates by S. Hasebe, R. Higuchi, T. Yokozeki and S. Takeda (University of Tokyo and JAXA), Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [C8](https://data.mendeley.com/datasets/74t7kcdgkr), [C24](https://data.mendeley.com/datasets/xcmzfsbd9t), [Q16](https://data.mendeley.com/datasets/w68dtmpfyf), [Q24](https://data.mendeley.com/datasets/cgtnjyggtm), [ASTM](https://data.mendeley.com/datasets/6zt73pcnxv), described in [Data in Brief](https://pmc.ncbi.nlm.nih.gov/articles/PMC9294053/). Changes made here: scans averaged, pictures cropped, damage outline added. The authors are not involved in this project.

The same team [showed in 2022](https://ouci.dntb.gov.ua/works/4V3ojaXl) that the surface can predict the hidden damage. This project adds the release decision, the "I don't know" answer and the count of parts released by mistake.

© 2026 Bhanu Prakash. The code is public to read, not free to reuse.
