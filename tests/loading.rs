mod common;

use std::path::Path;

use common::{Image, TempDir, decimals, object, sequence, words, write_object};
use dicom_dictionary_std::tags;
use glam::DVec3;
use trislice::{
    dicom::{Content, Decoder, Scan, Series},
    example,
    geometry::Spacing,
    loader::{Event, Loader, Pixels},
    report::Line,
    volume::{Bricks, Volume, Window},
};

fn scan(path: &Path) -> Scan {
    let mut loader = Loader::new(|| {});
    loader.scan(vec![path.into()]);
    match loader.wait() {
        Some(Event::Scanned(scan)) => scan,
        _ => panic!("expected a scan result"),
    }
}

struct Loaded {
    volume: Volume,
    window: Window,
    bricks: Bricks,
    damaged: usize,
}

fn load(series: &Series, phase: usize) -> Loaded {
    let mut loader = Loader::new(|| {});
    loader.load(series, phase);
    let Some(Event::VolumeStarted {
        grid,
        scale,
        window,
    }) = loader.wait()
    else {
        panic!("expected a volume");
    };
    let mut volume = Volume::new(*grid, scale);
    let mut damaged = 0;
    loop {
        match loader.wait().unwrap() {
            Event::Slice { index, data } => volume.slices[index] = Some(data),
            Event::Damaged(count) => damaged = count,
            Event::VolumeFinished(bricks) => {
                return Loaded {
                    volume,
                    window,
                    bricks,
                    damaged,
                };
            }
            _ => panic!("unexpected event"),
        }
    }
}

fn slice(instance: i32, z: f64, value: i16) -> Image {
    Image {
        instance,
        position: Some([0.0, 0.0, z]),
        pixels: words([value; 16]),
        ..Default::default()
    }
}

#[test]
fn slices_are_ordered_by_position_not_number() {
    let dir = TempDir::new("order");
    for (instance, z) in [(1, 6.0), (2, 2.0), (3, 4.0), (4, 0.0)] {
        // Names without an extension, as on patient CDs.
        slice(instance, z, z as i16).write(&dir.path().join(format!("IM{instance}")));
    }
    std::fs::write(dir.path().join("readme.txt"), "not an image").unwrap();
    let scan = scan(dir.path());
    assert_eq!((scan.series.len(), scan.unreadable), (1, 0));
    let series = &scan.series[0];
    assert_eq!(series.patient, "Phantom, Test");
    assert_eq!(series.study, "2024-01-31  Test study");
    assert_eq!(series.notice, None);

    let loaded = load(series, 0);
    assert_eq!(loaded.volume.loaded_range(), [0, 4]);
    for z in 0..4 {
        assert_eq!(loaded.volume.value([1, 1, z]), Some(2.0 * z as f64));
    }
    assert_eq!(loaded.bricks.range(), [0, 6]);
    let patient = DVec3::new(2.0, 1.0, 4.0);
    assert_eq!(loaded.volume.grid.voxel_at(patient), Some([2, 1, 2]));
}

#[test]
fn values_keep_their_units() {
    let dir = TempDir::new("units");
    for z in 0..3 {
        Image {
            signed: false,
            rescale: [2.0, -1000.0],
            window: Some([40.0, 400.0]),
            pixels: (0..16u16).flat_map(|_| 65535u16.to_le_bytes()).collect(),
            ..slice(z, z.into(), 0)
        }
        .write(&dir.path().join(z.to_string()));
    }
    let loaded = load(&scan(dir.path()).series[0], 0);
    assert_eq!(loaded.volume.value([0, 0, 0]), Some(65535.0 * 2.0 - 1000.0));
    assert_eq!((loaded.window.center, loaded.window.width), (40.0, 400.0));
}

#[test]
fn slices_with_different_scales_share_one() {
    let dir = TempDir::new("scales");
    for z in 0..3 {
        Image {
            modality: "PT",
            rescale: [1.0 + f64::from(z), 0.0],
            ..slice(z, z.into(), 100)
        }
        .write(&dir.path().join(z.to_string()));
    }
    let volume = load(&scan(dir.path()).series[0], 0).volume;
    for z in 0..3 {
        let value = volume.value([0, 0, z]).unwrap();
        assert!((value - 100.0 * (z as f64 + 1.0)).abs() < 2.0, "{value}");
    }
}

#[test]
fn wide_values_use_their_real_range() {
    let dir = TempDir::new("wide");
    for z in 0..3 {
        Image {
            modality: "RTDOSE",
            signed: false,
            bits: [32, 32],
            rescale: [0.001, 0.0],
            pixels: (0..16u32)
                .flat_map(|i| (i * 1000 + z as u32).to_le_bytes())
                .collect(),
            ..slice(z, z.into(), 0)
        }
        .write(&dir.path().join(z.to_string()));
    }
    let volume = load(&scan(dir.path()).series[0], 0).volume;
    assert!((volume.value([3, 3, 2]).unwrap() - 15.002).abs() < 0.001);
}

#[test]
fn repeated_positions_become_phases() {
    let dir = TempDir::new("phases");
    for instance in 0..8 {
        slice(instance, f64::from(instance % 4), instance as i16 / 4 * 100)
            .write(&dir.path().join(instance.to_string()));
    }
    let scan = scan(dir.path());
    let Content::Volume(phases) = &scan.series[0].content else {
        panic!("expected a volume");
    };
    assert_eq!(phases.len(), 2);
    assert_eq!(load(&scan.series[0], 0).volume.value([0, 0, 1]), Some(0.0));
    assert_eq!(
        load(&scan.series[0], 1).volume.value([0, 0, 1]),
        Some(100.0)
    );
}

#[test]
fn small_gaps_are_interpolated_and_reported() {
    let dir = TempDir::new("gaps");
    for z in [0, 1, 2, 4, 5] {
        slice(z, z.into(), z as i16 * 10).write(&dir.path().join(z.to_string()));
    }
    let scan = scan(dir.path());
    let series = &scan.series[0];
    assert!(series.notice.as_ref().unwrap().contains("interpolated"));
    let Content::Volume(phases) = &series.content else {
        panic!("expected a volume");
    };
    assert_eq!(phases[0].spacing, Spacing::Uneven { slices: 6 });
    let volume = load(series, 0).volume;
    for z in 0..6 {
        assert_eq!(volume.value([0, 0, z]), Some(10.0 * z as f64));
    }
}

#[test]
fn large_gaps_open_as_a_stack() {
    let dir = TempDir::new("large-gaps");
    for z in [0, 1, 2, 50] {
        slice(z, z.into(), 0).write(&dir.path().join(z.to_string()));
    }
    let scan = scan(dir.path());
    assert!(matches!(&scan.series[0].content, Content::Stack(frames) if frames.len() == 4));
    assert!(scan.series[0].notice.as_ref().unwrap().contains("gaps"));
}

#[test]
fn enhanced_multi_frame_files_are_volumes() {
    let dir = TempDir::new("enhanced");
    let image = Image {
        position: None,
        frames: 4,
        // Frames are stored from head to feet.
        pixels: words((0..4).flat_map(|frame| [frame * 100; 16])),
        ..Default::default()
    };
    let mut file = image.object();
    file.remove_element(tags::PIXEL_SPACING);
    file.put(sequence(
        tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE,
        vec![object(vec![
            sequence(
                tags::PIXEL_MEASURES_SEQUENCE,
                vec![object(vec![decimals(tags::PIXEL_SPACING, &[0.5, 0.5])])],
            ),
            sequence(
                tags::PLANE_ORIENTATION_SEQUENCE,
                vec![object(vec![decimals(
                    tags::IMAGE_ORIENTATION_PATIENT,
                    &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                )])],
            ),
            sequence(
                tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE,
                vec![object(vec![
                    decimals(tags::RESCALE_INTERCEPT, &[-50.0]),
                    decimals(tags::RESCALE_SLOPE, &[1.0]),
                ])],
            ),
        ])],
    ));
    let frames = (0..4).map(|frame| {
        object(vec![sequence(
            tags::PLANE_POSITION_SEQUENCE,
            vec![object(vec![decimals(
                tags::IMAGE_POSITION_PATIENT,
                &[0.0, 0.0, 9.0 - 3.0 * f64::from(frame)],
            )])],
        )])
    });
    file.put(sequence(
        tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE,
        frames.collect(),
    ));
    write_object(file, &dir.path().join("enhanced"));

    let volume = load(&scan(dir.path()).series[0], 0).volume;
    assert_eq!(volume.grid.dims, [4, 4, 4]);
    assert_eq!(volume.grid.finest_spacing(), 0.5);
    assert_eq!(volume.value([0, 0, 0]), Some(250.0));
    assert_eq!(volume.value([0, 0, 3]), Some(-50.0));
}

#[test]
fn damaged_slices_stay_blank() {
    let dir = TempDir::new("damaged");
    for z in 0..5 {
        let path = dir.path().join(z.to_string());
        slice(z, z.into(), 7).write(&path);
        if z == 1 {
            let bytes = std::fs::read(&path).unwrap();
            std::fs::write(&path, &bytes[..bytes.len() - 10]).unwrap();
        }
    }
    std::fs::write(
        dir.path().join("junk"),
        [&[0; 128][..], b"DICMxxxx"].concat(),
    )
    .unwrap();
    let scan = scan(dir.path());
    assert_eq!(scan.unreadable, 1);
    let loaded = load(&scan.series[0], 0);
    assert_eq!(loaded.damaged, 1);
    assert_eq!(loaded.volume.loaded_range(), [0, 5]);
}

#[test]
fn colour_and_inverted_images_are_stacks() {
    let dir = TempDir::new("colour");
    Image {
        samples: 3,
        bits: [8, 8],
        signed: false,
        photometric: "RGB",
        position: None,
        pixels: [10, 20, 30].repeat(16),
        ..Default::default()
    }
    .write(&dir.path().join("colour"));
    Image {
        series: "1.2.3.2",
        photometric: "MONOCHROME1",
        position: None,
        pixels: words(0..16),
        ..Default::default()
    }
    .write(&dir.path().join("inverted"));
    let scan = scan(dir.path());
    assert_eq!(scan.series.len(), 2);
    let mut loader = Loader::new(|| {});
    loader.load(&scan.series[0], 0);
    let Some(Event::Image { image, .. }) = loader.wait() else {
        panic!("expected an image");
    };
    assert!(matches!(image.pixels, Pixels::Rgb(rgb) if rgb[..3] == [10, 20, 30]));
    loader.load(&scan.series[1], 0);
    let Some(Event::Image { image, .. }) = loader.wait() else {
        panic!("expected an image");
    };
    assert!(matches!(image.pixels, Pixels::Gray { inverted: true, .. }));
}

#[test]
fn images_of_a_stack_keep_their_own_window() {
    let dir = TempDir::new("stack-windows");
    for (instance, center) in [(1, 500.0), (2, 20500.0)] {
        Image {
            modality: "DX",
            instance,
            position: None,
            window: Some([center, 1000.0]),
            ..Default::default()
        }
        .write(&dir.path().join(instance.to_string()));
    }
    let mut loader = Loader::new(|| {});
    loader.load(&scan(dir.path()).series[0], 0);
    let mut centers = [0.0; 2];
    for _ in 0..2 {
        let Some(Event::Image { index, image }) = loader.wait() else {
            panic!("expected an image");
        };
        let Pixels::Gray { window, .. } = image.pixels else {
            panic!("expected a gray image");
        };
        centers[index] = window.center;
    }
    assert_eq!(centers, [500.0, 20500.0]);
}

/// Real scanners write the same spacing and orientation with different rounding errors.
#[test]
fn rounding_errors_do_not_split_a_series() {
    let dir = TempDir::new("rounding");
    for z in 0..6 {
        let error = f64::from(z % 3) * 4e-8;
        Image {
            spacing: [0.29976374 + error, 0.29976377],
            orientation: [1.0, error, 0.0, 0.0, 1.0, -error],
            ..slice(z, f64::from(z) * 2.0, 0)
        }
        .write(&dir.path().join(z.to_string()));
    }
    let scan = scan(dir.path());
    assert_eq!(scan.series.len(), 1);
    assert_eq!(scan.series[0].notice, None);
    assert!(
        matches!(&scan.series[0].content, Content::Volume(phases) if phases[0].frames.len() == 6)
    );
}

#[test]
fn overlays_are_read_and_documents_are_counted() {
    let dir = TempDir::new("overlay");
    let mut image = Image {
        position: None,
        ..Default::default()
    }
    .object();
    let mut put = |element: u16, vr, value: dicom_core::PrimitiveValue| {
        image.put(dicom_core::DataElement::new(
            dicom_core::Tag(0x6000, element),
            vr,
            value,
        ));
    };
    use dicom_core::VR;
    put(0x0010, VR::US, 2u16.into());
    put(0x0011, VR::US, 2u16.into());
    put(
        0x0050,
        VR::SS,
        dicom_core::PrimitiveValue::I16([2, 3].into_iter().collect()),
    );
    put(
        0x3000,
        VR::OW,
        dicom_core::PrimitiveValue::U16([0b1001].into_iter().collect()),
    );
    write_object(image, &dir.path().join("image"));
    write_object(
        object(vec![dicom_core::DataElement::new(
            tags::SOP_CLASS_UID,
            VR::UI,
            dicom_core::PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.104.1"),
        )]),
        &dir.path().join("document"),
    );
    let scan = scan(dir.path());
    assert_eq!(
        (scan.series.len(), scan.documents, scan.unreadable),
        (1, 1, 0)
    );
    let overlay = Decoder::open(&dir.path().join("image"))
        .unwrap()
        .overlay()
        .unwrap();
    let covered: Vec<usize> = (0..16).filter(|&pixel| overlay[pixel]).collect();
    // Row 2, column 3 and the pixel diagonally below it.
    assert_eq!(covered, [6, 11]);
}

#[test]
fn reports_are_read_after_the_images() {
    let dir = TempDir::new("report");
    slice(1, 0.0, 0).write(&dir.path().join("image"));
    write_object(common::findings(), &dir.path().join("a-report"));
    let scan = scan(dir.path());
    assert_eq!(scan.series.len(), 2);
    assert_eq!(scan.series[0].images(), 1);
    let Content::Report { report, .. } = &scan.series[1].content else {
        panic!("expected a report");
    };
    assert_eq!(report.title, "Findings report");
    assert_eq!(report.facts[0], ("Date", "2024-01-31 08:25".into()));
    assert_eq!(report.facts[1], ("Status", "complete, verified".into()));
    let text = |name: &str, text: &str| Line::Text {
        name: name.into(),
        text: text.into(),
    };
    assert_eq!(
        report.lines,
        [
            Line::Field {
                name: "Dose".into(),
                value: "0.0000036 Gy".into()
            },
            Line::Heading {
                level: 0,
                text: "Findings".into()
            },
            text("", "Größe unverändert.\n\nNo fracture."),
        ]
    );
}

/// Decodes the pydicom sample files: `TRISLICE_SAMPLES=<folder> cargo test`.
#[test]
fn sample_files_decode() {
    let Some(folder) = std::env::var_os("TRISLICE_SAMPLES") else {
        return;
    };
    let folder = Path::new(&folder);
    let gray = |name: &str| {
        Decoder::open(&folder.join(name))
            .and_then(|decoder| decoder.gray(0, |value| value))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    };
    let original = gray("MR_small.dcm");
    for name in [
        "MR_small_RLE.dcm",
        "MR_small_bigendian.dcm",
        "MR_small_implicit.dcm",
        "MR_small_jp2klossless.dcm",
        "MR_small_jpeg_ls_lossless.dcm",
    ] {
        assert_eq!(gray(name), original, "{name}");
    }
    for name in [
        "693_J2KI.dcm",
        "J2K_pixelrep_mismatch.dcm",
        "JPEG2000.dcm",
        "JPEGLSNearLossless_08.dcm",
        "JPEGLSNearLossless_16.dcm",
        "image_dfl.dcm",
    ] {
        let values = gray(name);
        assert!(values.iter().min() < values.iter().max(), "{name}");
    }
    // The same test picture in many encodings: its first pixel is red.
    for name in [
        "SC_rgb_rle.dcm",
        "SC_rgb_jpeg_dcmtk.dcm",
        "SC_rgb_jpeg_gdcm.dcm",
        "SC_rgb_jls_lossy_line.dcm",
        "SC_rgb_jls_lossy_sample.dcm",
        "SC_rgb_gdcm_KY.dcm",
        "SC_ybr_full_422_uncompressed.dcm",
        "examples_jpeg2k.dcm",
        "examples_palette.dcm",
        "examples_rgb_color.dcm",
        "examples_ybr_color.dcm",
    ] {
        let decoder = Decoder::open(&folder.join(name)).unwrap();
        let rgb = decoder
            .rgb(0)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (columns, rows) = (decoder.format.columns, decoder.format.rows);
        assert_eq!(rgb.len(), columns * rows * 3, "{name}");
        eprintln!("{name}: {:?}", &rgb[..3]);
        if name.starts_with("SC_") {
            assert!(rgb[0] > 240 && rgb[1] < 15 && rgb[2] < 15, "{name}");
        }
    }
    let truncated = Decoder::open(&folder.join("MR_truncated.dcm"));
    assert!(truncated.is_err() || truncated.unwrap().gray(0, |value| value).is_err());
}

#[test]
fn example_skull_decodes_as_a_valid_ct_volume() {
    let mut loader = Loader::new(|| {});
    loader.scan_memory(example::NAME, example::DICOM);
    let Some(Event::Scanned(scan)) = loader.wait() else {
        panic!("expected a scan result");
    };
    assert_eq!(scan.unreadable, 0);
    assert_eq!(scan.documents, 0);
    assert_eq!(scan.series.len(), 1);

    let series = &scan.series[0];
    assert!(series.is_ct());
    assert!(series.is_bundled());
    assert_eq!(series.patient, "Visible Human Male");
    assert_eq!(series.study, "Example Head CT");
    assert_eq!(series.images(), 231);
    assert_eq!(
        series.window,
        Some(Window {
            center: 400.0,
            width: 1800.0,
        })
    );

    let loaded = load(series, 0);
    assert_eq!(loaded.damaged, 0);
    assert_eq!(loaded.volume.grid.dims, [380, 456, 231]);
    assert_eq!(
        loaded.window,
        Window {
            center: 400.0,
            width: 1800.0
        }
    );
    assert_eq!(
        loaded.volume.slices.iter().filter(|s| s.is_some()).count(),
        231
    );
    assert!(!loaded.bricks.ranges.is_empty());

    // Confirm real Hounsfield Units: exterior air near -1024 HU and cortical bone well above 1000 HU.
    let mid = loaded.volume.slices[115]
        .as_ref()
        .expect("mid slice loaded");
    let min_hu = mid
        .iter()
        .map(|&v| loaded.volume.scale.to_real(v))
        .fold(f64::INFINITY, f64::min);
    let max_hu = mid
        .iter()
        .map(|&v| loaded.volume.scale.to_real(v))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_hu <= -1000.0,
        "expected air near -1024 HU, got {min_hu}"
    );
    assert!(max_hu >= 1000.0, "expected bone >= 1000 HU, got {max_hu}");
}
