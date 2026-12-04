# Data validation

- The independent full inventory decoded all 61,319 archive files, reconciled all 100 metadata counts, and found no rejected or duplicate captures under its rules. Nine images below grayscale mean luminance 35 were flagged and retained. Exact repeats are checked within a camera. This does not detect all perceptually frozen or blurred images.

- Raw image filenames, camera IDs, and sizes matched the available archive index. The audit decoded 100 processed images, 30 logged rejects, and 30 other unprocessed images as a spot-check. Every sampled image decoded. This does not establish the quality of all images.
- The baseline reconciles 61,319 filenames with 60,147 analyzed images, 504 `tiny_file` rejects, and 668 unclassified omissions. It retains 2,943 analyzed images that have zero clean boxes. The saved and in-memory builds matched all 16,800 camera-hour rows.
- [Model registry](DATA_SOURCES.md) records the inherited checkpoint hash. The saved run settings were YOLO26l, 960 pixels, confidence 0.15, IoU 0.45, batch 16, class-agnostic NMS, and end-to-end inference disabled. Run linkage and independent accuracy remain unverified.
- Legacy filtering removed 11,305 of 571,367 boxes. Its class effect was uneven: approximately 5.67% of trucks, 5.55% of buses, 1.65% of cars, and 0.005% of motorcycles. Validate any proposed replacement on a varied labeled sample.
- The detailed export matches 10,915 boxes and supplies 10,342 non-Unknown labels. It differs from the notebook output and declared confidence cutoff. Use it for exploration only.
- Fifty-eight cameras are assigned to 28 named roads based on location text. Verify ambiguous road associations before expanding them.
- Keep observed zero, missing capture, invalid decode, quality exclusion, and inference error distinct. Record duplicate rules, joins, and unmatched counts. Snapshot comparisons remain sensitive to sampling, lighting, framing, and detector accuracy.

## Independent inference pilot

- The official release hash matched the inherited file before Ultralytics loaded the model. CPU pilot settings were PyTorch `2.9.1+cpu`, Ultralytics `8.4.216`, confidence 0.15, IoU 0.45, 960 pixels, batch 4, and four CPU threads. Inference used the external NMS path.
- Independently analyzed 40 frames from seven cameras (36 evenly sampled frames plus four low-light frames). All succeeded in 313.79 seconds. There were 387 boxes (318 car, 31 truck, 21 bus, 17 motorcycle) and six valid zeros.
- The [visual anchors](pilot_visual_anchors.csv) identify nine clear targets across six reviewed frames. Eight had a box covering the anchor with the expected coarse class. A distant motorcycle at camera 206 had no covering box. This is a targeted spot-check without exhaustive human annotation. It does not estimate precision or mAP.
- The paired count comparison matched 37 pilot images to the inherited manifest by camera, timestamp, and filename. There were 336 independent versus 314 legacy boxes, 30 identical image counts, and a mean absolute difference of 0.595 detections per image. The older output includes additional filtering rules.
- Running the same pilot command again returned the same output checksums in 0.07 seconds of processing, without another inference pass.
- A manually reviewed camera 150 frame named August 27 at 18:16:04 displays an embedded August 26 time on screen. Filename timestamps organize archive captures and can differ from embedded camera time. Temporal claims need this caveat. The full archive has not been checked for overlay-clock discrepancies.

## External joins

The enriched baseline retains all 16,800 unique camera-hour rows and original counts. Weather and the financial-institution calendar match all 10,578 observed cells. OSM corroborates 46 camera labels and covers 4,909 observed cells. Twelve metadata labels lack corroboration and 42 cameras still require road review. A nearest geometry is shown as a review candidate only. The enriched independent pilot has 40 weather and calendar matches and 12 corroborated road cells.
