# LUMEN
## Intelligent projection mapping for miniature facades

**December 23, 2026 · Phase 4 · Camera-view simulation**

Can one piece of artwork fit two different buildings without manually tracing their windows and doors? LUMEN uses a photograph to locate the wall, mask openings and adjust a night sky to the facade’s perspective. The creative goal is to swap scenery while reusing the same visual effect.

### What the prototype does

1. **Segment the wall.** Otsu’s method selects a brightness cutoff for each image. OpenCV cleans the mask and keeps the largest bright region.
2. **Identify openings.** A convex hull closes the doorway. Subtracting the wall reveals candidate openings. Shape and position distinguish the door from windows.
3. **Limit spill.** Shrink the mask inward, then measure how much illuminated area falls outside the intended wall and how much wall remains illuminated.
4. **Correct perspective.** Match four detected corners to a known flat template. Evaluate the resulting homography at window and door centers excluded from the fit.

### Evidence so far

| Experiment | Result | Interpretation |
|---|---|---|
| Five contrast levels on A | At 0.4 and 0.2 contrast, fixed cutoff 128 had zero intersection over union. Otsu exceeded 0.9999. | Automatic thresholding handled the simulated contrast change. |
| Six synthetic views × 11 margins | Only 1 px met the targets of at most 0.1% spill and at least 97% coverage on every view. Mean coverage was 98.16%. | Start at 1 px and reassess on camera images. |
| Angled A and B | Opening-center root mean squared error fell from 71.71 to 0.93 px and 49.65 to 0.88 px. | The homography helped on angled images. The rectangle fit was slightly better straight on. |

All results use generated images of two known, flat designs with bright walls and dark openings. Synthetic test results do not establish accuracy on physical models. Projector alignment, optical spill and live tracking remain untested.

### First real-photo test

Open LUMEN_Phase_4.ipynb in Colab and run all cells with the default settings. No ZIP upload, custom folders or Drive mount required. Print the two SVGs from LUMEN_Test_Kit.zip. Keep the black rectangles and trim the exterior. Mount flat on cardboard and use an evenly lit, dark backdrop.

| Photo | View | Expected openings |
|---|---|---|
| A_01.jpg | Pitched roof, straight on | 2 windows, 1 door |
| A_02.jpg | Pitched roof, 15° left | 2 windows, 1 door |
| B_01.jpg | Flat roof, straight on | 4 windows, 1 door |
| B_02.jpg | Flat roof, 15° left | 4 windows, 1 door |

In Step 14 set UPLOAD_PHOTOS to True and run that cell. Select all four JPEGs. Run Step 15 including the optional photo check in the same session. The initial A or B selects the template.

**Pass criteria** · Each outer outline follows the physical edge. Each opening has the intended label and stays dark. In the corrected front view, wall sides look parallel. Record mismatches even when counts are correct. Save example outputs before the runtime resets. To measure real spill and coverage, draw independent reference masks.

### Suggested year-end plan

- **Dec 23–24** · Run the four-photo check. Save one success and any failure cases.
- **Dec 26–27** · If detection works, complete the 24-shot checklist, including the first four. Reserve the six off-center shots for a final check. If detection fails, fix the largest recurring error before expanding.
- **Dec 28–29** · Animate the existing sky and apply the same sequence to both models. Keep the mask fixed for each stationary view.
- **Dec 30–31** · Record a 30–60 second comparison showing the input, detected features, mask and rendered effect. Publish the method, measured results and limitations alongside the demonstration.

**Future extension** · Project a known calibration pattern, measure correspondences between camera and projector coordinates, and verify alignment on the physical wall.
