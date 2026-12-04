# Data validation

- The independent full inventory decoded all 61,319 archive files, reconciled all 100 metadata counts, and found no rejected or duplicate captures under its rules. Nine images below grayscale mean luminance 35 were flagged and retained. Exact repeats are checked within a camera. This does not detect all perceptually frozen or blurred images.

- Raw image filenames, camera IDs, and sizes matched the available archive index. The audit decoded 100 processed images, 30 logged rejects, and 30 other unprocessed images as a spot-check. Every sampled image decoded. This does not establish the quality of all images.
- The baseline reconciles 61,319 filenames with 60,147 analyzed images, 504 `tiny_file` rejects, and 668 unclassified omissions. It retains 2,943 analyzed images that have zero clean boxes. The saved and in-memory builds matched all 16,800 camera-hour rows.
- [Model registry](DATA_SOURCES.md) records the inherited checkpoint hash. The saved run settings were YOLO26l, 960 pixels, confidence 0.15, IoU 0.45, batch 16, class-agnostic NMS, and end-to-end inference disabled. Run linkage and independent accuracy remain unverified.
- Legacy filtering removed 11,305 of 571,367 boxes. Its class effect was uneven: approximately 5.67% of trucks, 5.55% of buses, 1.65% of cars, and 0.005% of motorcycles. Validate any proposed replacement on a varied labeled sample.
- The detailed export matches 10,915 boxes and supplies 10,342 non-Unknown labels. It differs from the notebook output and declared confidence cutoff. Use it for exploration only.
- Fifty-eight cameras are assigned to 28 named roads based on location text. Verify ambiguous road associations before expanding them.
- Keep observed zero, missing capture, invalid decode, quality exclusion, and inference error distinct. Record duplicate rules, joins, and unmatched counts. Snapshot comparisons remain sensitive to sampling, lighting, framing, and detector accuracy.
