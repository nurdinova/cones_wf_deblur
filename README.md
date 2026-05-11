# Water–Fat Separation and Deblurring for Dual-Echo Cones MRI

Implementation of a 3D joint water–fat separation and deblurring framework for dual-echo Cones MRI with fieldmap-aware spatially-varying convolution modeling.

This code is based on:

> Wang D, Zwart NR, Pipe JG.  
> *Joint Water–Fat Separation and Deblurring for Spiral Imaging*.  
> Magnetic Resonance in Medicine. 2018;79(6):3218–3228.

---

## Method Overview

![WFS and Deblurring Diagram](repo_wf_deblur.png)

---

## Example Results

### Breast dual-echo Cones MRI

![Breast dual-echo Cones MRI](breast_cones_results.png)

---

## Notes

- Implemented using SigPy linear operators.
- Supports CPU (NumPy) and GPU (CuPy) execution.
- Spatially-varying convolution is implemented using soft frequency binning of the field map.

---

## Acknowledgments

Code editing assistance was provided using Claude Sonnet 4.6.
The method diagram was generated using ChatGPT Image Generation and refined by the authors.