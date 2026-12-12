//! Writes synthetic DICOM files. Real scans must never be used as test data.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use dicom_core::{
    DataElement, PrimitiveValue, Tag, VR, smallvec::SmallVec, value::DataSetSequence,
};
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};

/// A folder that is removed when the test ends.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("trislice-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One image to write. The defaults are a small signed CT slice.
#[derive(Clone)]
pub struct Image {
    pub series: &'static str,
    pub description: &'static str,
    pub modality: &'static str,
    pub instance: i32,
    pub columns: u16,
    pub rows: u16,
    pub samples: u16,
    pub bits: [u16; 2],
    pub signed: bool,
    pub photometric: &'static str,
    pub position: Option<[f64; 3]>,
    pub orientation: [f64; 6],
    pub spacing: [f64; 2],
    pub rescale: [f64; 2],
    pub window: Option<[f64; 2]>,
    pub padding: Option<u16>,
    pub frames: u32,
    pub pixels: Vec<u8>,
}

impl Default for Image {
    fn default() -> Self {
        Self {
            series: "1.2.3.1",
            description: "Synthetic",
            modality: "CT",
            instance: 1,
            columns: 4,
            rows: 4,
            samples: 1,
            bits: [16, 16],
            signed: true,
            photometric: "MONOCHROME2",
            position: Some([0.0; 3]),
            orientation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            spacing: [1.0, 1.0],
            rescale: [1.0, 0.0],
            window: None,
            padding: None,
            frames: 1,
            pixels: vec![0; 32],
        }
    }
}

fn strings(values: &[f64]) -> PrimitiveValue {
    PrimitiveValue::Strs(values.iter().map(f64::to_string).collect())
}

pub fn words(values: impl IntoIterator<Item = i16>) -> Vec<u8> {
    values.into_iter().flat_map(i16::to_le_bytes).collect()
}

impl Image {
    pub fn object(&self) -> InMemDicomObject {
        let mut object = InMemDicomObject::new_empty();
        let mut put = |tag: Tag, vr: VR, value: PrimitiveValue| {
            object.put(DataElement::new(tag, vr, value));
        };
        put(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE.into());
        put(
            tags::SOP_INSTANCE_UID,
            VR::UI,
            format!("{}.{}", self.series, self.instance).into(),
        );
        put(tags::STUDY_DATE, VR::DA, "20240131".into());
        put(tags::MODALITY, VR::CS, self.modality.into());
        put(tags::STUDY_DESCRIPTION, VR::LO, "Test study".into());
        put(tags::SERIES_DESCRIPTION, VR::LO, self.description.into());
        put(tags::PATIENT_NAME, VR::PN, "Phantom^Test".into());
        put(tags::STUDY_INSTANCE_UID, VR::UI, "1.2.3".into());
        put(tags::SERIES_INSTANCE_UID, VR::UI, self.series.into());
        put(tags::SERIES_NUMBER, VR::IS, "1".into());
        put(
            tags::INSTANCE_NUMBER,
            VR::IS,
            self.instance.to_string().into(),
        );
        if let Some(position) = self.position {
            put(tags::IMAGE_POSITION_PATIENT, VR::DS, strings(&position));
            put(
                tags::IMAGE_ORIENTATION_PATIENT,
                VR::DS,
                strings(&self.orientation),
            );
        }
        put(tags::SAMPLES_PER_PIXEL, VR::US, self.samples.into());
        put(
            tags::PHOTOMETRIC_INTERPRETATION,
            VR::CS,
            self.photometric.into(),
        );
        if self.samples > 1 {
            put(tags::PLANAR_CONFIGURATION, VR::US, 0u16.into());
        }
        if self.frames > 1 {
            put(
                tags::NUMBER_OF_FRAMES,
                VR::IS,
                self.frames.to_string().into(),
            );
        }
        put(tags::ROWS, VR::US, self.rows.into());
        put(tags::COLUMNS, VR::US, self.columns.into());
        put(tags::PIXEL_SPACING, VR::DS, strings(&self.spacing));
        put(tags::BITS_ALLOCATED, VR::US, self.bits[0].into());
        put(tags::BITS_STORED, VR::US, self.bits[1].into());
        put(tags::HIGH_BIT, VR::US, (self.bits[1] - 1).into());
        put(
            tags::PIXEL_REPRESENTATION,
            VR::US,
            u16::from(self.signed).into(),
        );
        if let Some(padding) = self.padding {
            put(tags::PIXEL_PADDING_VALUE, VR::US, padding.into());
        }
        if let Some([center, width]) = self.window {
            put(tags::WINDOW_CENTER, VR::DS, strings(&[center]));
            put(tags::WINDOW_WIDTH, VR::DS, strings(&[width]));
        }
        put(tags::RESCALE_INTERCEPT, VR::DS, strings(&[self.rescale[1]]));
        put(tags::RESCALE_SLOPE, VR::DS, strings(&[self.rescale[0]]));
        let pixels: SmallVec<[u8; 2]> = self.pixels.iter().copied().collect();
        put(tags::PIXEL_DATA, VR::OW, PrimitiveValue::U8(pixels));
        object
    }

    pub fn write(&self, path: &Path) {
        write_object(self.object(), path);
    }
}

pub fn write_object(object: InMemDicomObject, path: &Path) {
    object
        .with_meta(
            FileMetaTableBuilder::new()
                .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
                .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE),
        )
        .unwrap()
        .write_to_file(path)
        .unwrap();
}

pub fn sequence(tag: Tag, items: Vec<InMemDicomObject>) -> DataElement<InMemDicomObject> {
    DataElement::new(tag, VR::SQ, DataSetSequence::from(items))
}

pub fn decimals(tag: Tag, values: &[f64]) -> DataElement<InMemDicomObject> {
    DataElement::new(tag, VR::DS, strings(values))
}

pub fn object(elements: Vec<DataElement<InMemDicomObject>>) -> InMemDicomObject {
    InMemDicomObject::from_element_iter(elements)
}

/// A written report with a dose value, in the structure that hospitals use.
pub fn findings() -> InMemDicomObject {
    let string = |tag, vr, value: &str| DataElement::new(tag, vr, PrimitiveValue::from(value));
    let code = |tag, meaning: &str| {
        sequence(
            tag,
            vec![object(vec![string(tags::CODE_MEANING, VR::LO, meaning)])],
        )
    };
    let name = |meaning: &str| code(tags::CONCEPT_NAME_CODE_SEQUENCE, meaning);
    let kind = |value: &str| string(tags::VALUE_TYPE, VR::CS, value);
    let written = "Größe unverändert.\r\n \r\nNo fracture.";
    object(vec![
        string(tags::SPECIFIC_CHARACTER_SET, VR::CS, "ISO_IR 100"),
        string(tags::SOP_CLASS_UID, VR::UI, uids::BASIC_TEXT_SR_STORAGE),
        string(tags::STUDY_DATE, VR::DA, "20240131"),
        string(tags::CONTENT_DATE, VR::DA, "20240131"),
        string(tags::CONTENT_TIME, VR::TM, "082515"),
        string(tags::MODALITY, VR::CS, "SR"),
        string(tags::STUDY_DESCRIPTION, VR::LO, "Test study"),
        string(tags::PATIENT_NAME, VR::PN, "Phantom^Test"),
        string(tags::STUDY_INSTANCE_UID, VR::UI, "1.2.3"),
        string(tags::COMPLETION_FLAG, VR::CS, "COMPLETE"),
        string(tags::VERIFICATION_FLAG, VR::CS, "VERIFIED"),
        name("Findings report"),
        sequence(
            tags::CONTENT_SEQUENCE,
            vec![
                object(vec![
                    kind("NUM"),
                    name("Dose"),
                    sequence(
                        tags::MEASURED_VALUE_SEQUENCE,
                        vec![object(vec![
                            string(tags::NUMERIC_VALUE, VR::DS, "3.6000000000E-06"),
                            code(tags::MEASUREMENT_UNITS_CODE_SEQUENCE, "Gy"),
                        ])],
                    ),
                ]),
                object(vec![kind("IMAGE")]),
                object(vec![
                    kind("CONTAINER"),
                    name("Findings"),
                    sequence(
                        tags::CONTENT_SEQUENCE,
                        vec![object(vec![
                            kind("TEXT"),
                            name("Findings"),
                            string(tags::TEXT_VALUE, VR::UT, written),
                        ])],
                    ),
                ]),
            ],
        ),
    ])
}

/// Writes a synthetic head CT. It is lopsided on purpose: the nose points forward and a metal
/// bead sits on the patient's left, so that a mirrored view is obvious.
pub fn write_head(folder: &Path, size: u16, slices: u16) {
    use rayon::prelude::*;

    std::fs::create_dir_all(folder).unwrap();
    let pixel = 240.0 / f64::from(size);
    let gap = 220.0 / f64::from(slices);
    let ellipsoid = |p: [f64; 3], center: [f64; 3], radius: [f64; 3]| -> f64 {
        (0..3)
            .map(|axis| ((p[axis] - center[axis]) / radius[axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let value = |p: [f64; 3]| -> f64 {
        let [x, y, z] = p;
        if ellipsoid(p, [78.0, 0.0, 10.0], [4.0; 3]) < 1.0 {
            return 2800.0;
        }
        let head = ellipsoid(p, [0.0; 3], [76.0, 96.0, 100.0]);
        let nose = ellipsoid(p, [0.0, -96.0, -22.0], [13.0, 20.0, 20.0]);
        let neck = (x / 48.0).hypot((y - 18.0) / 52.0);
        if head < 0.91 {
            // Ventricles, a vessel with contrast agent and grainy brain tissue.
            let side = x.abs();
            if ellipsoid([side, y, z], [14.0, -8.0, 18.0], [7.0, 30.0, 12.0]) < 1.0 {
                return 8.0;
            }
            if (x - 18.0 - 14.0 * (z / 22.0).sin()).hypot(y + 22.0) < 2.6 {
                return 320.0;
            }
            return 36.0 + 5.0 * (x * 1.9).sin() * (y * 2.3).sin() * (z * 1.7).sin();
        }
        if head < 0.96 {
            // Two eye sockets open the skull.
            let sockets = ellipsoid([x.abs(), y, z], [32.0, -84.0, -8.0], [17.0, 18.0, 13.0]);
            return if sockets < 1.0 { 20.0 } else { 1100.0 };
        }
        if z < -60.0 && x.hypot(y - 34.0) < 13.0 {
            return 700.0;
        }
        if head < 1.0 || nose < 1.0 || (z < -50.0 && neck < 1.0) {
            return 45.0;
        }
        -1000.0
    };
    (0..slices).into_par_iter().for_each(|slice| {
        let z = -110.0 + gap * f64::from(slice);
        let pixels = words((0..size).flat_map(|row| {
            (0..size).map(move |column| {
                let x = -120.0 + pixel * (f64::from(column) + 0.5);
                let y = -120.0 + pixel * (f64::from(row) + 0.5);
                // Averaging nearby points softens the edges, as in a real scan.
                let offsets = [
                    [1.0, 1.0, 1.0],
                    [1.0, -1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                ];
                let sum: f64 = offsets
                    .iter()
                    .map(|o| {
                        value([
                            x + o[0] * pixel * 0.5,
                            y + o[1] * pixel * 0.5,
                            z + o[2] * gap * 0.5,
                        ])
                    })
                    .sum();
                (sum / 4.0 + 1024.0) as i16
            })
        }));
        Image {
            description: "Head 0.5 mm",
            instance: i32::from(slice) + 1,
            columns: size,
            rows: size,
            position: Some([-120.0 + pixel / 2.0, -120.0 + pixel / 2.0, z]),
            spacing: [pixel, pixel],
            rescale: [1.0, -1024.0],
            window: Some([40.0, 400.0]),
            pixels,
            ..Default::default()
        }
        .write(&folder.join(format!("IM{slice:05}")));
    });
}
