# Stitch 2.0 beta

Experimental automatic embroidery digitizing for flat-color commercial artwork. This release replaces the original row-by-row stitch planner with object-based processing. It is not yet certified or demonstrated equivalent to professional digitizing software.

## Workflow

Upload artwork, edit or merge the detected palette, set fabric, size and hoop, and digitize. Automatic plans a stitch type for each connected object. Custom mode supports global settings and per-object stitch type, row spacing, angle, length, compensation and underlay. Select an object from the object list to edit, apply and regenerate. Save a .stitch project with the source image, settings, palette and object overrides, then reopen it and regenerate. DST, PES, EXP, JEF, VP3, PEC, XXX and U01 export through PyEmbroidery.

## Engine

- Stable palette detection, background handling and union of same-thread masks.
- Object geometry and traced polygon boundaries with holes; medial skeleton paths for narrow objects.
- Serpentine staggered tatami, turning satin along simple centerlines, running and bean stitches. Unsafe or branched satin geometry falls back to fill.
- Inset edge run, center run, zigzag and sparse fill underlay options. Directional fill compensation and satin rail compensation.
- Interior path routing and bounded A* for disconnected scan spans, lock stitches at starts/ends and trim handling. Color grouping and large-first ordering; approximate center-first cap object ordering.
- Object-level settings, machine output, stitch simulation, project save/open, short stitch and hoop warnings.

The algorithms are independent and use existing NumPy, SciPy, Pillow and PyEmbroidery dependencies. No paid API or external service is required. SVG uploads are still rasterized; vector outlines are traced from the masks. Object identity is derived from the current size and palette; changing geometry resets object settings. Preview is the pre-encoding command sequence; machine encoders may alter it.

## Testing

Python 3.12: install requirements and run `python -m unittest discover -s tests -v`. For combined UI/API development use `vercel dev`. Physical stitch-out testing on representative fabrics and comparison with professional files are required before production use. Cap-specific registration, branching satin decomposition, lettering, true vector import, push compensation, editable control points, overlap construction, and specialty embroidery remain incomplete. Fabric presets are unvalidated starting estimates. No guarantee of professional results or compatible machine hoop identifiers.

Reference: [Embroidery Legacy Digitizing User Guide](https://embroiderylegacy.com/wp-content/uploads/2025/08/ELDUserGuide.pdf), [Ink/Stitch routing concepts](https://inkstitch.org/tutorials/routing/), [PyEmbroidery](https://github.com/EmbroidePy/pyembroidery).
