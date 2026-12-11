# ecl-lab manual

## What the app measures

An ECL image is dim. At the lowest concentrations of a calibration the whole signal can sit
within one or two digital numbers (DN) of the sensor's black level. ecl-lab therefore reads
each RAW photosite as the sensor recorded it: no demosaicing, no white balance, no tone curve,
no colour matrix. It subtracts the black level and keeps the four Bayer sites apart (R, two G,
B). The signal of a frame is the **mean DN above black** inside the region, per channel; G is
the mean of both green sites.

This differs from the route of the paper (Gajjala et al., *Biosens. Bioelectron.* 309 (2026)
118823), where the RAW files were developed into 16-bit TIFFs and the red channel linearised
with the inverse sRGB curve. Both routes are linear in the light collected, so slopes and
detection limits agree in kind; reading the photosites directly removes the development step
and any setting that could differ between files.

## RAW files are not all stored the same way

Phone apps write DNG differently. ecl-lab detects, for every file, how the data are stored:

| Seen in | Black | White | Values |
|---|---|---|---|
| MotionCam, some versions | 64 | 1023 | as recorded |
| MotionCam 3.5.5 | 0 | 65535 | multiples of 65535/959 = 68.34 |
| ECLiCare app | 64 | 1023 | as recorded, read noise below black |

A rescaled file is recognised from the spacing of the levels that occur, and divided back to
the sensor's own DN, so frames stored differently can share a calibration. The Files tab shows
each file's encoding; mixed encodings usually mean different app versions or days, so check the
exposure settings.

## The region

Draw the region where the electrode emits, on the brightest frame. The suggestion keeps the
largest bright blob of that frame and fits a disc to it, slightly smaller so the edge of the
electrode stays out. The same region is read on every frame, so the phone must not move between
frames. Use an annulus to measure a ring, or the electrode edge only.

## Choosing the radius

The Calibration tab can scan discs of growing radius about the region's centre and plot the
slope and the LOD against the radius. Inside the area that emits, the slope stays about
constant; once the disc takes in area that does not emit, the slope falls. ecl-lab recommends
the largest radius whose slope is still within 5 % of its maximum and shows it beside the
current one. It does not recommend the radius with the lowest LOD: with a few blank frames the
LOD jumps from one radius to the next, and its minimum, picked on the same frames, is optimistic.

## The map, and the circle it suggests

Look at the map before drawing the region. It shows, block by block, where the electrode
emits. Make it from a bright frame that is not in the calibration (a standard above the fit
range): the region is then set by the electrode, not chosen on the frames it calibrates. The
calibration-slope map is offered too, labelled optimistic.

The suggested circle is centred on the bright part of the map and its radius maximises the
signal-to-noise ratio of the region's mean. What that radius is depends on how the noise
behaves, and ecl-lab asks the blank frames: it reads them through discs of growing radius and
fits the variance of a disc's mean as a + b/N, where a is noise common to the whole frame (an
offset that moves every pixel together) and b the noise that averages away cell by cell. If
most of it is common, a larger disc only adds dim area and the best circle is small; if it is
independent, a larger disc helps until the signal fades. With fewer than two blanks the noise
is assumed independent, which favours large circles.

## The tally

Below a few DN the histogram of a channel is a count of zeros, ones and twos. Concentration
moves photosites out of the zero bin. The Signals tab shows that share for every frame: a frame
that is mostly zeros is at the floor of the sensor. Its mean is still a valid signal, but it
is quantised, and a longer exposure or a higher ISO will help more than a better fit.

## Calibration and detection limit

The line is fitted by least squares to the individual frames of the standards (not to level
means) up to the concentration you choose. Net signal = mean DN minus the mean of the blank
frames.

LOD = k · s_blank / slope and LOQ = 10 · s_blank / slope, where **s_blank is the standard
deviation of the blank frames' mean DN**, frame to frame. The pixel SD inside one frame is a
different quantity (how single photosites scatter around the region's mean) and cannot stand in
for it.
k = 3 by default, as in the paper; 3.3 is the IUPAC choice. Quote k with the LOD, use at least
three blank frames, and take the blanks in the same session and with the same settings as the
standards.

Welch's t-test compares each level's frame means with the blank frames. A level with p ≥ 0.05
cannot be told from the blank, whatever the line says.

## What ecl-lab does not do

- No time-resolved ECL: each frame is one exposure. Videos and potentiostat records are for a
  later version.
- No dark-frame subtraction beyond the black level stored in the file. Take a dark frame (lens
  covered, same exposure) as a blank if you suspect a hot or warm sensor.
- No correction for a phone that moved between frames.
