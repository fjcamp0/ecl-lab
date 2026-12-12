# ecl-lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25124556.svg)](https://doi.org/10.5281/zenodo.25124556)

Electrochemiluminescence (ECL) calibration from phone RAW images, with a Streamlit interface.
You photograph the electrode during ECL for a blank and a series of standards, and ecl-lab
gives you the signal of every frame in digital numbers (DN) above black, the calibration line
in each colour channel, detection limits from the blanks, and a test of each level against
the blank.

It is the third of a family: image-lab (absorbance), reflect-lab (reflectance), ecl-lab
(emission). The method follows

> R. K. R. Gajjala, M. Díaz, P. Lopez-Iturri, I. Picallo, E. D'Arrigo, S. Rodríguez-Muiña,
> C. Eguizabal, N. Sojic, F. Falcone, F. J. del Campo. Nanomolar electrochemiluminescence via
> smartphone: Image encoding matters. *Biosensors and Bioelectronics* 309 (2026) 118823.
> https://doi.org/10.1016/j.bios.2026.118823

ecl-lab reads the RAW photosites directly, per Bayer site, rather than through a developed
TIFF; `MANUAL.md` says why and what it changes.

## How to cite

Please cite the paper when you use ecl-lab (`CITATION.cff` holds it; GitHub's *Cite this
repository* button):

```bibtex
@article{gajjala_ecl_smartphone_2026,
  author  = {Gajjala, Rajendra Kumar Reddy and D{\'i}az, Mikel and Lopez-Iturri, Peio and
             Picallo, Imanol and D'Arrigo, Elisa and Rodr{\'i}guez-Mui{\~n}a, Stephania and
             Eguizabal, Cristina and Sojic, Neso and Falcone, Francisco and
             del Campo, Francisco Javier},
  title   = {Nanomolar electrochemiluminescence via smartphone: Image encoding matters},
  journal = {Biosensors and Bioelectronics},
  volume  = {309},
  pages   = {118823},
  year    = {2026},
  doi     = {10.1016/j.bios.2026.118823}
}
```

and, for the software itself:

```bibtex
@software{delcampo_ecllab_2026,
  author    = {del Campo, Francisco Javier},
  title     = {ecl-lab: electrochemiluminescence calibration from phone RAW images},
  year      = {2026},
  version   = {1.0.2},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25124557},
  url       = {https://github.com/fjcamp0/ecl-lab},
  license   = {Apache-2.0}
}
```

The software is archived on Zenodo: https://doi.org/10.5281/zenodo.25124556 (all versions; this DOI always resolves to the latest). Version 1.0.2 is https://doi.org/10.5281/zenodo.25124557.

## Install and run

You need [uv](https://docs.astral.sh/uv/). Double-click the launcher for your system
(`start.bat`, `start.command`, `start.sh`); it offers to install uv if it is missing, then
installs the exact versions in `uv.lock` and opens the app in the browser. From a terminal:

```bash
uv sync --extra test
uv run streamlit run app.py
```

Everything runs locally; the app listens on localhost only.

## Workflow

1. **Files.** A local folder (read in place), a zip, or loose DNG files. Roles and
   concentrations are guessed from file **and folder** names (`049nm_IMG_….dng` in a folder
   `0.0488uM`); check and correct them in the table. Pixel-identical copies are excluded, and
   files whose name and folder disagree are flagged.
2. **Map.** Where the electrode emits, block by block, from a bright frame outside the fit
   (independent) or from the calibration slope (optimistic). Suggests a circle, centre and
   radius, that maximises the S/N of its mean under a noise model fitted to the blank frames.
3. **Region.** The suggested circle, or one drawn by hand (circle, rectangle, annulus; click to
   centre), in cells of the 2 × 2 Bayer grid.
4. **Signals.** Mean DN above black per frame and channel, and the share of photosites at 0, 1,
   2, 3 and 4+ DN.
5. **Calibration.** Line of net signal against concentration per channel (level means ± SD,
   axes following the fit range), LOD and LOQ from the blanks, Welch's test of each level
   against the blank, unknowns, and a radius scan as a check on the region.
6. **Export.** A zip with every table, the run's YAML and a provenance record.

## Tests

```bash
uv run pytest
```

The tests against real data run only where the paper's images are available: set `ECL_DATA` to
their folder (and `ECL_REF_CSV` to the reference table of an independent analysis); otherwise
they are skipped.

## Use of AI

ecl-lab was designed by F. Javier del Campo and programmed using Claude Code (Anthropic).
[`AI_USE.md`](AI_USE.md) says who did what, how the code was checked, and what that means for
users.

## Licence

Apache 2.0, without warranty. Fonts and logos are not covered by it: see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Funding

<p><img src="assets/funding/MICIU_AEI.png" alt="Logos of the Ministerio de Ciencia, Innovación y Universidades and of the Agencia Estatal de Investigación" width="420"><br>
<sub>Grant RED2022-134120-T funded by MICIU/AEI/10.13039/501100011033.</sub></p>

The work behind ecl-lab and its paper was also funded by the Euroregion New
Aquitaine–Euskadi–Navarre through the ECLiCare and ECLiCare2 project grants, and by the ECLectic
project, which received funding from the European Union's Horizon Europe MSCA Doctoral Network
programme under Grant Agreement 101119951.
