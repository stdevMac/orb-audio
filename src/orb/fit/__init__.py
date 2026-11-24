"""Offline analysis: recordings in, parameters of the three-part model out.

    segment   find the events of a recording, its noise floor, event vs texture
    modes     damped sinusoids by sub-band ESPRIT (order by ESTER, kept only if
              stable across windows), two-stage decay, pitch glide
    event     one event -> modes + transient wavelets + residual band envelopes
    texture   a sustained sound -> band levels, modulation spectra, cross-band
              correlation, micro-event statistics, harmonic layer
    variation many events of a class -> prototypes + spreads
    pack      rounding and the generated modules of `orb.render.fits`
    metrics   distances between a recording and its resynthesis

scipy is allowed here (never under `orb.render`). The synthesis side is
`orb.render.engines.core`; the two share one filter bank (`core.Bank`), so
what is measured is what is rendered. CLI: `scripts/fit_sound.py`.
"""

SR = 48000
