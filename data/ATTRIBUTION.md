# Dataset attribution and redistribution

**dataset-all, version 1** (2025-02-27 9:24am). Provided by a Roboflow user. Published on Roboflow Universe in the **zdzdzdfive** workspace. The workspace identifies the source and does not establish a personal author name.

- [Original project](https://universe.roboflow.com/zdzdzdfive/dataset-all-qtfpq)
- [Original dataset version](https://universe.roboflow.com/zdzdzdfive/dataset-all-qtfpq/dataset/1)
- Exported via roboflow.com on 16 April 2025 at 02:44 GMT.
- [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) ([legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en)). Retain attribution, link the license and state changes when sharing. No endorsement is implied. Material is supplied as is, without warranties, subject to the license. Other rights may apply.

The export's README.dataset.txt and data.yaml both identify CC BY 4.0. The original attribution file is preserved alongside this notice. The online version page did not permit automated verification at release preparation. These license and attribution statements follow the contemporaneous export. No individual creator name or separate persistent identifier was supplied in it.

## What changed

The source export already contained auto-oriented images stretched to 640 × 640 pixels, with EXIF orientation removed, and YOLO-format labels. The release distributes the exported JPEG and label bytes unchanged. The authors reorganized files into scene-disjoint partitions and interpreted the four numerical codes as foreign object, material block, hole and crack. The prefixes of old filenames do not specify the study partitions. Use split_per_image.csv. Only the split assignment, grouping metadata and descriptive class names were added to the image dataset. The release includes reproducible hash records for both file types.

Derived records in the repository describe these images, their grouping, synthetic degradation, detection matching and statistical analysis. Preserve this source credit when reusing the underlying data. The image license does not set the license for software or detector weights.
