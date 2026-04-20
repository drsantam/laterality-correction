'''
This function will take a RTStructureSet as an input and will go through all the ROIs in the structureset. It will be used to correct the contours when the contours for lateralized structures like kidney, lung etc are drawn on the contralateral side. For example, if the structureset has Kidney_R and parts of the contour extend to the left side then the contours on the left side should be removed. 
The determination of the right and left will be done based on the CT image dicom coordinate system. Thus the function will take as input a set of DICOM images and the RTStructureSet file which will be referened by the Referenced Series Instance UID parameter. 
Laterality in the image will be determined from the usual dicom coordinate system based on the CT isocenter. 
Note that we need to do this directly on the structureset instead of creating nifti files. 
'''

import os
import re
import logging
import pydicom
from pydicom.uid import generate_uid
from pathlib import Path

logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Patterns that indicate laterality in ROI names
LATERALITY_PATTERNS = {
    "R": [
        re.compile(r"[_\s]R$", re.IGNORECASE),
        re.compile(r"[_\s]Rt$", re.IGNORECASE),
        re.compile(r"[_\s]Right$", re.IGNORECASE),
        re.compile(r"^R[_\s]", re.IGNORECASE),
        re.compile(r"^Rt[_\s]", re.IGNORECASE),
        re.compile(r"^Right[_\s]", re.IGNORECASE),
    ],
    "L": [
        re.compile(r"[_\s]L$", re.IGNORECASE),
        re.compile(r"[_\s]Lt$", re.IGNORECASE),
        re.compile(r"[_\s]Left$", re.IGNORECASE),
        re.compile(r"^L[_\s]", re.IGNORECASE),
        re.compile(r"^Lt[_\s]", re.IGNORECASE),
        re.compile(r"^Left[_\s]", re.IGNORECASE),
    ],
}


def detect_laterality(roi_name: str) -> str | None:
    """Return 'R', 'L', or None based on the ROI name."""
    for side, patterns in LATERALITY_PATTERNS.items():
        for pat in patterns:
            if pat.search(roi_name):
                return side
    return None



def contour_centroid_x(contour_data) -> float:
    """Compute the mean X coordinate of a contour polygon.

    ContourData is a flat list of [x1, y1, z1, x2, y2, z2, ...].
    """
    xs = [float(contour_data[i]) for i in range(0, len(contour_data), 3)]
    return sum(xs) / len(xs)


MIDLINE_X = 0.0


def correct_laterality(rtstruct_path: str, output_path: str | None = None) -> str:
    """Remove disjointed contours that lie entirely on the wrong side for
    lateralized ROIs.

    For a ROI labelled as right-sided (_R), any separate contour polygon whose
    centroid is on the patient-left side of the midline (x > 0 in the
    DICOM LPS coordinate system) is removed.  Vice-versa for left-sided ROIs.

    The midline is x=0 (scanner isocenter), which is orientation-independent
    and does not require CT images.

    Parameters
    ----------
    rtstruct_path : str
        Path to the input RTSTRUCT DICOM file.
    output_path : str, optional
        Path for the corrected RTSTRUCT file.  If None, the original file
        is overwritten.

    Returns
    -------
    str
        Path to the saved corrected RTSTRUCT file.
    """
    rs = pydicom.dcmread(rtstruct_path)
    midline_x = MIDLINE_X
    logger.info(f"Using midline X = {midline_x} (scanner isocenter)")

    roi_number_to_name = {
        int(roi.ROINumber): roi.ROIName for roi in rs.StructureSetROISequence
    }

    total_removed = 0

    for roi_contour in rs.ROIContourSequence:
        roi_num = int(roi_contour.ReferencedROINumber)
        roi_name = roi_number_to_name.get(roi_num, f"Unknown_{roi_num}")
        side = detect_laterality(roi_name)
        if side is None:
            logger.debug(f"  {roi_name}: no laterality detected, skipping")
            continue

        if not hasattr(roi_contour, "ContourSequence") or roi_contour.ContourSequence is None:
            logger.debug(f"  {roi_name}: no contour sequence, skipping")
            continue

        logger.info(f"Processing ROI: {roi_name}  (detected side={side}, contours={len(roi_contour.ContourSequence)})")

        kept = []
        removed_count = 0

        for idx, contour in enumerate(roi_contour.ContourSequence):
            cx = contour_centroid_x(contour.ContourData)
            cz = float(contour.ContourData[2])  # Z of first point (same for all points on a slice)
            n_pts = int(contour.NumberOfContourPoints)

            # In DICOM LPS: x > midline = patient left, x < midline = patient right
            on_wrong_side = False
            if side == "R" and cx > midline_x:
                on_wrong_side = True
            elif side == "L" and cx < midline_x:
                on_wrong_side = True

            action = "REMOVE" if on_wrong_side else "KEEP"
            logger.debug(
                f"    contour {idx}: z={cz:.2f}, centroid_x={cx:.2f}, "
                f"midline={midline_x:.2f}, pts={n_pts} -> {action}"
            )

            if on_wrong_side:
                removed_count += 1
            else:
                kept.append(contour)

        if removed_count > 0:
            logger.info(
                f"  -> {roi_name}: removed {removed_count} contour(s), "
                f"kept {len(kept)}"
            )
            total_removed += removed_count
            roi_contour.ContourSequence = kept if kept else None
        else:
            logger.info(f"  -> {roi_name}: all {len(kept)} contours OK, nothing removed")

    logger.info(f"Total contours removed: {total_removed}")

    if output_path is None:
        output_path = rtstruct_path

    new_uid = generate_uid()
    rs.SOPInstanceUID = new_uid
    rs.file_meta.MediaStorageSOPInstanceUID = new_uid
    logger.info(f"New SOPInstanceUID: {new_uid}")

    rs.save_as(output_path)
    logger.info(f"Saved corrected RTSTRUCT to: {output_path}")
    return output_path


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    rtstruct_files = [f for f in os.listdir(data_dir) if not f.startswith("CT.") and "_corrected" not in f]
    if len(rtstruct_files) != 1:
        raise RuntimeError(f"Expected exactly 1 RTSTRUCT file in {data_dir}, found {len(rtstruct_files)}")
    rtstruct_path = os.path.join(data_dir, rtstruct_files[0])
    correct_laterality(rtstruct_path)
