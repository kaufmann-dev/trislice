#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "idc-index>=0.10",
#     "imagecodecs>=2024.12",
#     "numpy>=2.0",
#     "pydicom>=3.0",
# ]
# ///
"""Builds Trislice's bundled example human skull CT (`assets/example-skull.dcm`).

Source dataset:
    National Library of Medicine — Visible Human Project (Visible Human Male, Frozen CT)
    Distributed via NCI Imaging Data Commons (`nlm_visible_human_project`)
    SeriesInstanceUID: 1.3.6.1.4.1.5962.1.3.32.4.1672334394.26545
    Slices used: Z = -250.0 .. -20.0 mm (231 axial slices at native 0.527344 x 0.527344 x 1.0 mm)
    Terms: NLM Terms and Conditions (May 21, 2019) — Courtesy of the U.S. National Library of Medicine.

Usage:
    uv run tools/build_example_skull.py
    uv run tools/build_example_skull.py --source-dir /path/to/downloaded/series
"""

from __future__ import annotations

import argparse
import glob
import os
import tempfile
from pathlib import Path

import imagecodecs
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.sequence import Sequence
from pydicom.uid import (
    EnhancedCTImageStorage,
    JPEG2000,
    JPEG2000Lossless,
    PYDICOM_IMPLEMENTATION_UID,
)

SERIES_UID = "1.3.6.1.4.1.5962.1.3.32.4.1672334394.26545"
Z_MIN = -250.0
Z_MAX = -20.0
# Native 512x512 crop around the head (zero XY resampling blur): 380 cols x 456 rows.
COL_START = 66
COL_END = 446
ROW_START = 19
ROW_END = 475
AIR_FLOOR_HU = -900
RESCALE_INTERCEPT = -1024
HU_MAX = 3071

# Deterministic UIDs for the derived bundled sample (under DICOM 2.25 UUID root).
STUDY_UID = "2.25.249168341209567418203948172635490182736"
DERIVED_SERIES_UID = "2.25.249168341209567418203948172635490182737"
SOP_INSTANCE_UID = "2.25.249168341209567418203948172635490182738"
FRAME_OF_REF_UID = "2.25.249168341209567418203948172635490182739"


def download_series(target_dir: Path) -> Path:
    from idc_index import IDCClient

    target_dir.mkdir(parents=True, exist_ok=True)
    client = IDCClient()
    client.download_from_selection(seriesInstanceUID=[SERIES_UID], downloadDir=str(target_dir))
    return target_dir


def load_head_volume(source_dir: Path) -> tuple[np.ndarray, list[float], tuple[float, float], tuple[float, float]]:
    files = glob.glob(os.path.join(source_dir, "**", "*.dcm"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No DICOM files found under {source_dir}")

    slices: list[tuple[float, pydicom.Dataset]] = []
    for path in files:
        header = pydicom.dcmread(path, stop_before_pixels=True)
        z = float(header.ImagePositionPatient[2])
        if Z_MIN - 0.1 <= z <= Z_MAX + 0.1:
            slices.append((z, pydicom.dcmread(path)))

    slices.sort(key=lambda item: item[0])
    if len(slices) != 231:
        raise RuntimeError(f"Expected 231 head slices in [{Z_MIN}, {Z_MAX}], found {len(slices)}")

    first = slices[0][1]
    ps_row, ps_col = float(first.PixelSpacing[0]), float(first.PixelSpacing[1])
    ipp0 = [float(v) for v in first.ImagePositionPatient]
    x_origin = ipp0[0] + COL_START * ps_col
    y_origin = ipp0[1] + ROW_START * ps_row
    zs = [z for z, _ in slices]

    vol = np.empty((len(slices), ROW_END - ROW_START, COL_END - COL_START), dtype=np.int32)
    for k, (_, ds) in enumerate(slices):
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        crop = ds.pixel_array[ROW_START:ROW_END, COL_START:COL_END].astype(np.float64) * slope + intercept
        vol[k] = np.round(crop).astype(np.int32)

    # Repair the single known laterally shifted slice at Z = -55.0 mm in the 1994 Frozen CT.
    idx55 = min(range(len(zs)), key=lambda i: abs(zs[i] - (-55.0)))
    if abs(zs[idx55] - (-55.0)) < 0.01 and 0 < idx55 < len(zs) - 1:
        vol[idx55] = (vol[idx55 - 1] + vol[idx55 + 1]) // 2

    # Clamp exterior air scanner noise well below tissue/lung HU to -1024 for clean compression.
    vol = np.where(vol < AIR_FLOOR_HU, RESCALE_INTERCEPT, vol)
    vol = np.clip(vol, RESCALE_INTERCEPT, HU_MAX)
    stored = (vol - RESCALE_INTERCEPT).astype(np.uint16)
    return stored, zs, (ps_row, ps_col), (x_origin, y_origin)


def build_enhanced_ct(
    stored: np.ndarray,
    zs: list[float],
    spacing: tuple[float, float],
    origin: tuple[float, float],
    level: int,
) -> FileDataset:
    n_frames, rows, cols = stored.shape
    ps_row, ps_col = spacing
    x_origin, y_origin = origin
    transfer_syntax = JPEG2000Lossless if level == 0 else JPEG2000

    frames = [imagecodecs.jpeg2k_encode(stored[k], level=level) for k in range(n_frames)]

    meta = FileMetaDataset()
    meta.FileMetaInformationVersion = b"\x00\x01"
    meta.MediaStorageSOPClassUID = EnhancedCTImageStorage
    meta.MediaStorageSOPInstanceUID = SOP_INSTANCE_UID
    meta.TransferSyntaxUID = transfer_syntax
    meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
    meta.ImplementationVersionName = "TRISLICE_EXAMPLE"

    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
    ds.SOPClassUID = EnhancedCTImageStorage
    ds.SOPInstanceUID = SOP_INSTANCE_UID
    ds.StudyInstanceUID = STUDY_UID
    ds.SeriesInstanceUID = DERIVED_SERIES_UID
    ds.FrameOfReferenceUID = FRAME_OF_REF_UID

    ds.PatientName = "Visible Human Male"
    ds.PatientID = "VHP-M"
    ds.StudyDescription = "Example Head CT"
    ds.SeriesDescription = "Human Skull · 0.53 mm"
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.Modality = "CT"
    ds.PatientPosition = "HFS"
    ds.ImageComments = (
        "Visible Human Male CT head (native 0.53 x 0.53 x 1.0 mm cropped subset, source UID "
        f"{SERIES_UID}). Courtesy of the U.S. National Library of Medicine."
    )

    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = rows
    ds.Columns = cols
    ds.NumberOfFrames = str(n_frames)
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = "1"
    ds.RescaleIntercept = str(RESCALE_INTERCEPT)
    ds.RescaleType = "HU"
    ds.WindowCenter = "400"
    ds.WindowWidth = "1800"

    # Shared functional groups: orientation, native pixel spacing, HU rescale, default Bone window.
    shared = Dataset()

    plane_orient = Dataset()
    plane_orient.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    shared.PlaneOrientationSequence = Sequence([plane_orient])

    pixel_measures = Dataset()
    pixel_measures.PixelSpacing = [f"{ps_row:.6f}", f"{ps_col:.6f}"]
    pixel_measures.SliceThickness = "1.0"
    shared.PixelMeasuresSequence = Sequence([pixel_measures])

    pixel_transform = Dataset()
    pixel_transform.RescaleSlope = "1"
    pixel_transform.RescaleIntercept = str(RESCALE_INTERCEPT)
    pixel_transform.RescaleType = "HU"
    shared.PixelValueTransformationSequence = Sequence([pixel_transform])

    voi_lut = Dataset()
    voi_lut.WindowCenter = "400"
    voi_lut.WindowWidth = "1800"
    shared.FrameVOILUTSequence = Sequence([voi_lut])

    ds.SharedFunctionalGroupsSequence = Sequence([shared])

    # Per-frame functional groups: exact LPS position of each slice.
    per_frame = []
    for z in zs:
        fg = Dataset()
        pos = Dataset()
        pos.ImagePositionPatient = [f"{x_origin:.4f}", f"{y_origin:.4f}", f"{z:.1f}"]
        fg.PlanePositionSequence = Sequence([pos])
        per_frame.append(fg)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per_frame)

    ds.PixelData = encapsulate(frames, has_bot=True)
    ds["PixelData"].is_undefined_length = True
    return ds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Directory containing already-downloaded VHP-M Frozen DICOM files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "example-skull.dcm",
        help="Output Enhanced CT DICOM path.",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=80,
        help="JPEG 2000 quality level (0 = lossless, 80 = high-quality lossy ~4.5 MB).",
    )
    args = parser.parse_args()

    if args.source_dir is not None:
        stored, zs, spacing, origin = load_head_volume(args.source_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="trislice-vhp-") as tmp:
            download_series(Path(tmp))
            stored, zs, spacing, origin = load_head_volume(Path(tmp))

    ds = build_enhanced_ct(stored, zs, spacing, origin, level=args.level)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(args.output, enforce_file_format=True)
    size_mb = args.output.stat().st_size / 1_000_000
    print(
        f"Wrote {args.output} ({size_mb:.2f} MB, {stored.shape[2]}x{stored.shape[1]}x{stored.shape[0]}, "
        f"spacing={spacing[0]:.6f}x{spacing[1]:.6f}x1.0mm, j2k level={args.level})"
    )


if __name__ == "__main__":
    main()
