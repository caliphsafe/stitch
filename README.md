# Stitch

Automatic embroidery digitizing studio by 43DOU. This is an experimental first release for flat-color artwork. It generates actual needle coordinates and machine commands, rather than renaming an image as an embroidery file.

## Usage

Upload PNG, JPEG, WebP, BMP or SVG (SVG is rasterized in the browser). Select physical width, fabric, hoop, machine format and background handling. Automatic is the default. The detected thread palette appears immediately after artwork upload. The Colors preview uses the selected thread colors. Click a source swatch or the image to select a color, recolor it with the color picker, or choose Same as another color to merge the masks into one thread layer; this works in either digitizing mode. The thread color limit is a maximum, not a required count. Automatic background removal may treat white as blank fabric; use Keep all opaque colors to stitch the white. Custom mode exposes density, stitch length, angle, pull compensation, stitch type, underlay, trims and thread recoloring. Preview the planned stitches, scrub through the sequence and export the machine file plus a separate thread order chart.

## Implementation

- Static, responsive interface and a single Python digitizing endpoint. No account, API key, database or paid AI inference is needed.
- Foreground detection, adaptive palette reduction, connected component analysis, physical-size raster masks, principal-axis geometry, row-track routing, experimental straight satin/center running stitch heuristics, staggered fill, center/sparse cross underlay, pull compensation, nearest-object ordering, tie stitches, trims and hoop checks.
- PyEmbroidery 1.5.1 encodes DST, PES, EXP, JEF, VP3, PEC, XXX and U01. Machine-specific thread charts, trim encodings and hoop mappings vary.
- The preview represents the pre-encoding stitch plan; the encoder can add or modify machine commands.
- Uploaded artwork is sent to the server for processing in memory; there is no deliberate persistent image storage.

## Local development

Python 3.12 is recommended. Install requirements with `python -m pip install -r requirements.txt`. Use `vercel dev` for the combined app, or run `python -m unittest discover -s tests` for engine and format round-trip tests.

## Reference and limitations

The publicly available [Embroidery Legacy Digitizing User Guide](https://embroiderylegacy.com/wp-content/uploads/2025/08/ELDUserGuide.pdf), particularly chapters 2 and 5, informed the independent design of the stitch controls and sequencing. See also [Ink/Stitch workflow](https://inkstitch.org/docs/workflow/) and [PyEmbroidery](https://github.com/EmbroidePy/pyembroidery). No proprietary software or guide assets are included.

This is not yet equivalent to professional manual digitizing. Curved or branching satin columns, small lettering, photo stitching, appliqué, cap-specific center-out routing, 3D puff, push compensation, true contour underlay, vector-native geometry, and object-level path editing need further development. Always inspect exports in machine-compatible software and test stitch on scrap before production. The fabric recipes are initial engineering estimates, not validated settings. DST color data and trim handling vary by machine; the thread chart is separate. Hoop dimensions in the editor are a geometric check, not a guarantee of a matching machine hoop identifier.
