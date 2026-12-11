# Use of AI in ecl-lab

ecl-lab was designed by **F. Javier del Campo** (BCMaterials) and programmed with
**Claude Code**, Anthropic's AI coding assistant (model Claude Opus 5.5), in December 2026.
This note says who did what, how the result was checked, and what that means for you as a
user.

## Who did what

**F. Javier del Campo** conceived the tool and set its scope: an app for electrochemiluminescence
calibration from phone RAW images, in line with his earlier tools image-lab and reflect-lab,
following the method of the paper cited in the README. He decided the workflow (look at the
electrode's emission map first, then choose the region, then calibrate), asked for the region
to be suggested as a circle from the map, for the radius scan and its recommendation, for error
bars and axes that follow the fit range, for the export of figures, for an independent audit of
the code and for public release. He chose which of the assistant's proposals to adopt.

**Claude Code** wrote the code, the tests, the README and the manual. It also proposed several
technical choices, each adopted after discussion with the author: reading RAW photosites per
Bayer site without demosaicing; detecting apps that rescale 10-bit RAW data to 16 bits from the
spacing of the stored levels, and taking the scale from the rest of the series when a frame is
ambiguous; the tally of photosites at 0, 1, 2, 3 and 4+ DN; the radial scan computed from
cumulative ring sums; the noise model var = a + b/N fitted to the blank frames, which decides
how large the suggested circle should be.

**The data and the method are not the assistant's.** The method, the phone set-up and the
images used for development and testing come from the authors of the paper cited in the README.

## How the result was checked

- **Automated tests** (35 in version 1.0) check the calculations against inputs of known
  answer: rescaled and native RAW levels, Bayer layouts, file and folder names, a Gaussian
  emission spot whose optimal circle is known analytically, calibration lines with known slope,
  and the app itself, driven end to end through Streamlit's test harness.
- **Real data.** On the ECL images of the paper, ecl-lab reproduces to 1e-9 DN the red-channel
  means computed by an independent analysis script of the same images, for each of the RAW
  encodings found in them.
- **Independent audit.** Before release the code was audited read-only by a second AI system,
  OpenAI's Codex, which reported 18 defects (an export crash, stale results in the app, an
  ambiguous DN scale for frames with few levels, scientific notation in file names, file names
  of uploads, the boundary of the radius scan, and others). All were fixed, with tests.
- **Literature.** The paper cited was checked against the author's Zotero library and Crossref.
- **Human review.** The author tested the app on the paper's data. The source code has been
  reviewed through its tests and results, not line by line.

## What this means for you

- ecl-lab is research software, released under the Apache License 2.0 **without warranty**.
  It has not been peer-reviewed as software.
- Check its numbers on your own set-up before you rely on them, and quote the settings of the
  run (`run.yaml` in the results zip records them).
- The responsibility for results obtained with it, and for how they are reported, lies with
  whoever uses it. If you publish such results, cite the paper in the README.
- Errors and doubts: please open an issue at https://github.com/fjcamp0/ecl-lab/issues.
