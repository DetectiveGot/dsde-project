# Visualization guidelines

- Choose a chart by what is measured, why it is compared, and how it will be encoded. Keep overview, road, spatial, time, and coverage views comprehensible independently.
- Use fixed vehicle-family colors: car `#0072B2`, motorcycle `#E69F00`, truck `#009E73`, bus `#CC79A7`, van `#56B4E9`, other `#949494`. Use sequential light-to-dark scales for magnitude and diverging scales around a defensible reference value.
- Sort bars and start the value axis at zero. Use a shared denominator for 100% composition. Use chronological lines with gaps, shared-scale heatmaps, and matched-day small multiples. Map marker radius scales with the square root so area represents the rate.
- Clearly label axes, units, legends, and sample sizes. Distinguish missing cells from observed zeros. Display detections alongside rates and coverage. Use neutral surfaces and avoid decorative marks.
- Reuse chart functions in `src/traffic_visualization.py`. Verify filter intersections and empty states with tests, then check keyboard use and narrow screens in a browser when available.
- Label the active dataset and pilot scope. The map legend uses the same radius function as its markers. The Insights tab follows the selected capture scope, uses coarse headline classes, and displays matched denominators.
