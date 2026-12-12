"""
ecl-lab — electrochemiluminescence calibration from phone RAW images.

Reads DNG frames as digital numbers above black, per Bayer site, through a region of interest;
fits net signal against concentration; gives detection limits from the blanks and a test of each
level against them. Companion to image-lab (absorbance) and reflect-lab (reflectance).
"""

__version__ = "1.0.2"

# The method's citation (verified against Crossref, 11 Dec 2026).
PAPER = (
    "R. K. R. Gajjala, M. Díaz, P. Lopez-Iturri, I. Picallo, E. D'Arrigo, S. Rodríguez-Muiña, "
    "C. Eguizabal, N. Sojic, F. Falcone, F. J. del Campo. Nanomolar electrochemiluminescence via "
    "smartphone: Image encoding matters. Biosensors and Bioelectronics 309 (2026) 118823."
)
PAPER_DOI = "10.1016/j.bios.2026.118823"
