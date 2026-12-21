//! Reading DICOM files: finding them, grouping their images into series and decoding pixels.

use std::{
    borrow::Cow,
    fmt,
    fs::File,
    hash::{Hash, Hasher},
    io::{Cursor, Read},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use dicom_core::{PrimitiveValue, Tag, value::Value};
use dicom_dictionary_std::{tags, uids};
use dicom_encoding::adapters::PixelDataObject;
use dicom_object::{DefaultDicomObject, InMemDicomObject, OpenFileOptions};
use dicom_pixeldata::PixelDecoder;
use jpeg2000_decoder::{DecodeOptions, TypedSamples, decode_codestream};
use rayon::prelude::*;

use crate::{
    geometry::{Grid, Pose, Spacing, check_spacing},
    report::Report,
    volume::{Scale, Window},
};

/// Fewest slices that make a volume worth reformatting.
const MIN_SLICES: usize = 3;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("The file could not be read")]
    Unreadable,
    #[error("The image data is missing or incomplete")]
    Incomplete,
    #[error("This image format is not supported ({0})")]
    Unsupported(String),
}

/// Pixel layout shared by all frames of a file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Format {
    pub columns: usize,
    pub rows: usize,
    pub samples: usize,
    pub bits_allocated: u32,
    pub bits_stored: u32,
    pub high_bit: u32,
    pub signed: bool,
    pub planar: bool,
    pub photometric: String,
}

impl Format {
    fn read(object: &InMemDicomObject) -> Option<Self> {
        let number = |tag| int(object, tag).and_then(|value| u32::try_from(value).ok());
        let bits_allocated = number(tags::BITS_ALLOCATED)?;
        let bits_stored = number(tags::BITS_STORED)
            .filter(|&bits| bits > 0 && bits <= bits_allocated)
            .unwrap_or(bits_allocated);
        let format = Self {
            columns: number(tags::COLUMNS)? as usize,
            rows: number(tags::ROWS)? as usize,
            samples: number(tags::SAMPLES_PER_PIXEL).unwrap_or(1) as usize,
            bits_allocated,
            bits_stored,
            high_bit: number(tags::HIGH_BIT)
                .filter(|&bit| bit + 1 >= bits_stored && bit < bits_allocated)
                .unwrap_or(bits_stored - 1),
            signed: number(tags::PIXEL_REPRESENTATION) == Some(1),
            planar: number(tags::PLANAR_CONFIGURATION) == Some(1),
            photometric: text(object, tags::PHOTOMETRIC_INTERPRETATION),
        };
        let usable = format.columns > 0
            && format.rows > 0
            && matches!(format.samples, 1 | 3)
            && matches!(format.bits_allocated, 1 | 8 | 16 | 32);
        usable.then_some(format)
    }

    pub fn is_color(&self) -> bool {
        self.samples == 3 || self.photometric == "PALETTE COLOR"
    }

    /// Low gray values are shown bright.
    pub fn is_inverted(&self) -> bool {
        self.photometric == "MONOCHROME1"
    }

    fn pixels(&self) -> usize {
        self.columns * self.rows
    }

    /// Keeps the stored bits of a raw value and applies its sign.
    fn interpret(&self, raw: i64) -> i64 {
        let value = (raw >> (self.high_bit + 1 - self.bits_stored)) & ((1 << self.bits_stored) - 1);
        if self.signed && value >> (self.bits_stored - 1) & 1 == 1 {
            value - (1 << self.bits_stored)
        } else {
            value
        }
    }

    /// Lowest and highest value that the stored bits can hold.
    pub fn value_range(&self) -> [i64; 2] {
        if self.signed {
            let half = 1i64 << (self.bits_stored - 1);
            [-half, half - 1]
        } else {
            [0, (1i64 << self.bits_stored) - 1]
        }
    }
}

/// Where a DICOM object lives: a file on disk or bundled bytes in memory.
#[derive(Clone)]
pub enum Source {
    File(Arc<Path>),
    Memory {
        name: &'static str,
        bytes: &'static [u8],
    },
}

impl Source {
    pub fn matches_path(&self, path: &Path) -> bool {
        matches!(self, Self::File(file) if &**file == path)
    }

    pub fn is_memory(&self) -> bool {
        matches!(self, Self::Memory { .. })
    }
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Memory { name, bytes } => f
                .debug_struct("Memory")
                .field("name", name)
                .field("len", &bytes.len())
                .finish(),
        }
    }
}

impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::File(a), Self::File(b)) => a == b,
            (Self::Memory { name: a, .. }, Self::Memory { name: b, .. }) => a == b,
            _ => false,
        }
    }
}

impl Eq for Source {}

impl Hash for Source {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::File(path) => path.hash(state),
            Self::Memory { name, .. } => name.hash(state),
        }
    }
}

/// One image: a whole file, or one frame of a multi-frame file.
#[derive(Clone, Debug)]
pub struct Frame {
    pub source: Source,
    pub index: u32,
    pub pose: Option<Pose>,
    /// Distance between rows and between columns.
    pub spacing: Option<[f64; 2]>,
    /// Slope and intercept from stored values to real units.
    pub rescale: [f64; 2],
    instance: i64,
}

/// One block of slices, sorted along the slice normal.
#[derive(Clone, Debug)]
pub struct Phase {
    pub frames: Vec<Frame>,
    pub spacing: Spacing,
    pub grid: Grid,
}

#[derive(Clone, Debug)]
pub enum Content {
    /// Repeated blocks (contrast phases, echoes) at the same position, usually just one.
    Volume(Vec<Phase>),
    Stack(Vec<Frame>),
    Report {
        file: Arc<Path>,
        report: Report,
    },
}

#[derive(Clone, Debug)]
pub struct Series {
    pub patient: String,
    pub study: String,
    pub modality: String,
    pub description: String,
    pub format: Format,
    pub window: Option<Window>,
    pub padding: Option<i64>,
    pub content: Content,
    /// Something the user should know about this series.
    pub notice: Option<String>,
    sort_key: (String, String, i64, String),
}

impl Series {
    /// What the interface calls this series.
    pub fn name(&self) -> &str {
        if self.description.is_empty() {
            "Unnamed series"
        } else {
            &self.description
        }
    }

    pub fn images(&self) -> usize {
        match &self.content {
            Content::Volume(phases) => phases.iter().map(|phase| phase.frames.len()).sum(),
            Content::Stack(frames) => frames.len(),
            Content::Report { .. } => 0,
        }
    }

    pub fn contains(&self, path: &Path) -> bool {
        let matches = |frames: &[Frame]| frames.iter().any(|frame| frame.source.matches_path(path));
        match &self.content {
            Content::Volume(phases) => phases.iter().any(|phase| matches(&phase.frames)),
            Content::Stack(frames) => matches(frames),
            Content::Report { file, .. } => &**file == path,
        }
    }

    pub fn is_bundled(&self) -> bool {
        let bundled = |frames: &[Frame]| frames.iter().any(|frame| frame.source.is_memory());
        match &self.content {
            Content::Volume(phases) => phases.iter().any(|phase| bundled(&phase.frames)),
            Content::Stack(frames) => bundled(frames),
            Content::Report { .. } => false,
        }
    }

    pub fn is_ct(&self) -> bool {
        self.modality == "CT"
    }
}

#[derive(Debug, Default)]
pub struct Scan {
    pub series: Vec<Series>,
    /// DICOM files that could not be read.
    pub unreadable: usize,
    /// Embedded PDF documents, which are not supported.
    pub documents: usize,
}

struct Header {
    uid: String,
    study_uid: String,
    number: i64,
    patient: String,
    study: String,
    study_date: String,
    modality: String,
    description: String,
    format: Format,
    window: Option<Window>,
    padding: Option<i64>,
    frames: Vec<Frame>,
}

/// Finds all images in the given files and folders. Returns `None` when cancelled.
pub fn scan(paths: &[PathBuf], cancelled: &AtomicBool, progress: &AtomicUsize) -> Option<Scan> {
    let mut files = Vec::new();
    for path in paths {
        collect_files(path, &mut files, cancelled);
    }
    files.sort();
    files.dedup();

    let unreadable = AtomicUsize::new(0);
    let documents = AtomicUsize::new(0);
    let found: Vec<FileKind> = files
        .par_iter()
        .filter_map(|path| {
            if cancelled.load(Ordering::Relaxed) || !is_dicom(path) {
                return None;
            }
            progress.fetch_add(1, Ordering::Relaxed);
            match guarded(|| read_header(path)) {
                Ok(FileKind::Document) => {
                    documents.fetch_add(1, Ordering::Relaxed);
                    None
                }
                Ok(FileKind::Other) => None,
                Ok(kind) => Some(kind),
                Err(_) => {
                    unreadable.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        })
        .collect();
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let mut headers = Vec::new();
    let mut series = Vec::new();
    for kind in found {
        match kind {
            FileKind::Image(header) => headers.push(*header),
            FileKind::Report(report) => series.push(*report),
            _ => {}
        }
    }
    series.extend(group(headers));
    series.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));
    Some(Scan {
        series,
        unreadable: unreadable.into_inner(),
        documents: documents.into_inner(),
    })
}

/// Reads an in-memory DICOM object (such as a bundled multi-frame example scan).
pub fn scan_bytes(name: &'static str, bytes: &'static [u8]) -> Scan {
    let source = Source::Memory { name, bytes };
    let mut series = Vec::new();
    let mut unreadable = 0;
    let mut documents = 0;
    match guarded(|| read_header_bytes(source)) {
        Ok(FileKind::Image(header)) => {
            series = group(vec![*header]);
            series.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));
        }
        Ok(FileKind::Report(report)) => series.push(*report),
        Ok(FileKind::Document) => documents = 1,
        Ok(FileKind::Other) => {}
        Err(_) => unreadable = 1,
    }
    Scan {
        series,
        unreadable,
        documents,
    }
}

/// Damaged files must never take the app down, so a panic in a decoder is an ordinary error.
pub fn guarded<T>(work: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or(Err(Error::Incomplete))
}

fn collect_files(path: &Path, files: &mut Vec<PathBuf>, cancelled: &AtomicBool) {
    if !path.is_dir() {
        files.push(path.to_path_buf());
        return;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        if cancelled.load(Ordering::Relaxed) {
            return;
        }
        // Linked folders are skipped, because they can form endless loops.
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => collect_files(&entry.path(), files, cancelled),
            Ok(_) if entry.path().is_file() => files.push(entry.path()),
            _ => {}
        }
    }
}

fn is_dicom(path: &Path) -> bool {
    let mut start = [0; 132];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut start))
        .is_ok()
        && &start[128..] == b"DICM"
}

/// What a DICOM file holds.
enum FileKind {
    Image(Box<Header>),
    Report(Box<Series>),
    Document,
    Other,
}

/// Reads everything but the pixels from a file on disk.
fn read_header(path: &Path) -> Result<FileKind, Error> {
    let object = OpenFileOptions::new()
        .read_until(tags::PIXEL_DATA)
        .open_file(path)
        .map_err(|_| Error::Unreadable)?;
    read_header_object(Source::File(path.into()), object)
}

/// Reads everything but the pixels from bundled bytes in memory.
fn read_header_bytes(source: Source) -> Result<FileKind, Error> {
    let Source::Memory { bytes, .. } = source else {
        return Err(Error::Unreadable);
    };
    let object = OpenFileOptions::new()
        .read_until(tags::PIXEL_DATA)
        .from_reader(Cursor::new(bytes))
        .map_err(|_| Error::Unreadable)?;
    read_header_object(source, object)
}

fn read_header_object(source: Source, object: DefaultDicomObject) -> Result<FileKind, Error> {
    let Some(format) = Format::read(&object) else {
        let class = text(&object, tags::SOP_CLASS_UID);
        return Ok(if class == uids::ENCAPSULATED_PDF_STORAGE {
            FileKind::Document
        } else if let (Source::File(path), Some(report)) = (source, Report::read(&object)) {
            FileKind::Report(Box::new(report_series(&path, &object, report)))
        } else {
            FileKind::Other
        });
    };
    let instance = int(&object, tags::INSTANCE_NUMBER).unwrap_or(0);
    let count = int(&object, tags::NUMBER_OF_FRAMES).unwrap_or(1).max(1) as u32;

    let shared = item(&object, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE, 0);
    let frames = (0..count)
        .map(|index| {
            let own = item(
                &object,
                tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE,
                index as usize,
            );
            // Enhanced files keep these values in nested groups, other files at the top level.
            let find = |group: Tag, tag: Tag| {
                [own, shared]
                    .into_iter()
                    .flatten()
                    .filter_map(|source| item(source, group, 0))
                    .find_map(|source| floats(source, tag))
                    .or_else(|| floats(&object, tag))
            };
            let position = find(tags::PLANE_POSITION_SEQUENCE, tags::IMAGE_POSITION_PATIENT);
            let orientation = find(
                tags::PLANE_ORIENTATION_SEQUENCE,
                tags::IMAGE_ORIENTATION_PATIENT,
            );
            let transform = tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE;
            let rescale = |tag| find(transform, tag).map(|values| values[0]);
            Frame {
                source: source.clone(),
                index,
                pose: position
                    .zip(orientation)
                    .and_then(|(position, orientation)| {
                        Pose::new(position.try_into().ok()?, orientation.try_into().ok()?)
                    }),
                spacing: find(tags::PIXEL_MEASURES_SEQUENCE, tags::PIXEL_SPACING)
                    .or_else(|| floats(&object, tags::IMAGER_PIXEL_SPACING))
                    .and_then(|values| <[f64; 2]>::try_from(values).ok())
                    .filter(|values| values.iter().all(|&value| value > 0.0)),
                rescale: [
                    rescale(tags::RESCALE_SLOPE)
                        .filter(|&slope| slope != 0.0)
                        .unwrap_or(1.0),
                    rescale(tags::RESCALE_INTERCEPT).unwrap_or(0.0),
                ],
                instance,
            }
        })
        .collect();

    let window_value = |tag| {
        [
            Some(&*object),
            shared.and_then(|source| item(source, tags::FRAME_VOILUT_SEQUENCE, 0)),
            item(&object, tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE, 0)
                .and_then(|source| item(source, tags::FRAME_VOILUT_SEQUENCE, 0)),
        ]
        .into_iter()
        .flatten()
        .find_map(|source| floats(source, tag))
        .map(|values| values[0])
    };
    let window = window_value(tags::WINDOW_CENTER)
        .zip(window_value(tags::WINDOW_WIDTH))
        .filter(|&(_, width)| width >= 1.0)
        .map(|(center, width)| Window { center, width });

    Ok(FileKind::Image(Box::new(Header {
        uid: text(&object, tags::SERIES_INSTANCE_UID),
        study_uid: text(&object, tags::STUDY_INSTANCE_UID),
        number: int(&object, tags::SERIES_NUMBER).unwrap_or(0),
        patient: person_name(&text(&object, tags::PATIENT_NAME)),
        study: study_name(&object),
        study_date: text(&object, tags::STUDY_DATE),
        modality: text(&object, tags::MODALITY),
        description: text(&object, tags::SERIES_DESCRIPTION),
        padding: int(&object, tags::PIXEL_PADDING_VALUE).map(|value| format.interpret(value)),
        format,
        window,
        frames,
    })))
}

fn study_name(object: &InMemDicomObject) -> String {
    let parts = [
        pretty_date(&text(object, tags::STUDY_DATE)),
        text(object, tags::STUDY_DESCRIPTION),
    ];
    let name = parts.join("  ");
    if name.trim().is_empty() {
        "Unnamed study".into()
    } else {
        name.trim().into()
    }
}

/// Every report gets its own entry, after the images of its study.
fn report_series(path: &Path, object: &InMemDicomObject, report: Report) -> Series {
    let patient = person_name(&text(object, tags::PATIENT_NAME));
    Series {
        study: study_name(object),
        modality: text(object, tags::MODALITY),
        description: report.title.clone(),
        format: Format::default(),
        window: None,
        padding: None,
        notice: None,
        sort_key: (
            patient.clone(),
            study_key(
                &text(object, tags::STUDY_DATE),
                &text(object, tags::STUDY_INSTANCE_UID),
            ),
            i64::MAX,
            report.title.clone(),
        ),
        patient,
        content: Content::Report {
            file: path.into(),
            report,
        },
    }
}

fn study_key(date: &str, uid: &str) -> String {
    format!("{date} {uid}")
}

pub(crate) fn item(object: &InMemDicomObject, tag: Tag, index: usize) -> Option<&InMemDicomObject> {
    object.get(tag)?.items()?.get(index)
}

fn floats(object: &InMemDicomObject, tag: Tag) -> Option<Vec<f64>> {
    let values = object.get(tag)?.to_multi_float64().ok()?;
    (!values.is_empty() && values.iter().all(|value| value.is_finite())).then_some(values)
}

fn int(object: &InMemDicomObject, tag: Tag) -> Option<i64> {
    object.get(tag)?.to_int().ok()
}

pub(crate) fn text(object: &InMemDicomObject, tag: Tag) -> String {
    object
        .get(tag)
        .and_then(|element| element.to_str().ok())
        .map(|value| value.trim_matches([' ', '\0']).to_owned())
        .unwrap_or_default()
}

/// `Family^Given^Middle` to `Family, Given Middle`.
pub(crate) fn person_name(raw: &str) -> String {
    let alphabetic = raw.split('=').next().unwrap_or_default();
    let mut parts = alphabetic
        .split('^')
        .map(str::trim)
        .filter(|part| !part.is_empty());
    let family = parts.next().unwrap_or("Unnamed patient").to_owned();
    let given = parts.collect::<Vec<_>>().join(" ");
    if given.is_empty() {
        family
    } else {
        format!("{family}, {given}")
    }
}

pub(crate) fn pretty_date(raw: &str) -> String {
    if raw.len() == 8 && raw.bytes().all(|byte| byte.is_ascii_digit()) {
        format!("{}-{}-{}", &raw[..4], &raw[4..6], &raw[6..])
    } else {
        raw.to_owned()
    }
}

/// Groups images into series, and each series into volumes and one stack for the rest.
fn group(headers: Vec<Header>) -> Vec<Series> {
    let mut by_uid: Vec<Vec<Header>> = Vec::new();
    let mut index = std::collections::HashMap::new();
    for header in headers {
        let slot = *index.entry(header.uid.clone()).or_insert_with(|| {
            by_uid.push(Vec::new());
            by_uid.len() - 1
        });
        by_uid[slot].push(header);
    }
    by_uid.into_iter().flat_map(split_series).collect()
}

struct Block {
    format: Format,
    window: Option<Window>,
    padding: Option<i64>,
    frames: Vec<Frame>,
}

fn split_series(headers: Vec<Header>) -> Vec<Series> {
    let first = &headers[0];
    let template = Series {
        patient: first.patient.clone(),
        study: first.study.clone(),
        modality: first.modality.clone(),
        description: first.description.clone(),
        format: first.format.clone(),
        window: first.window,
        padding: first.padding,
        content: Content::Stack(Vec::new()),
        notice: None,
        sort_key: (
            first.patient.clone(),
            study_key(&first.study_date, &first.study_uid),
            first.number,
            first.uid.clone(),
        ),
    };

    let mut blocks: Vec<Block> = Vec::new();
    for header in headers {
        for frame in header.frames {
            let fits = |block: &&mut Block| {
                let other = &block.frames[0];
                block.format == header.format
                    && same_spacing(other.spacing, frame.spacing)
                    && match (other.pose, frame.pose) {
                        (Some(a), Some(b)) => a.same_orientation(&b),
                        (None, None) => true,
                        _ => false,
                    }
            };
            // Neighbouring images nearly always belong together, so look at the newest first.
            match blocks.iter_mut().rev().find(fits) {
                Some(block) => block.frames.push(frame),
                None => blocks.push(Block {
                    format: header.format.clone(),
                    window: header.window,
                    padding: header.padding,
                    frames: vec![frame],
                }),
            }
        }
    }

    let mut series = Vec::new();
    let mut rest = Vec::new();
    let mut notice = None;
    for block in blocks {
        match build_phases(&block) {
            Ok((phases, note)) => series.push(Series {
                format: block.format,
                window: block.window,
                padding: block.padding,
                content: Content::Volume(phases),
                notice: note,
                ..template.clone()
            }),
            Err(reason) => {
                notice = notice.or(reason);
                rest.push(block);
            }
        }
    }
    if let Some(first) = rest.first() {
        let (format, window, padding) = (first.format.clone(), first.window, first.padding);
        let mut frames: Vec<Frame> = rest.into_iter().flat_map(|block| block.frames).collect();
        frames.sort_by_key(|frame| (frame.instance, frame.index));
        series.push(Series {
            format,
            window,
            padding,
            content: Content::Stack(frames),
            notice: notice.map(str::to_owned),
            ..template
        });
    }
    series
}

/// Scanners round the same spacing differently from slice to slice.
fn same_spacing(a: Option<[f64; 2]>, b: Option<[f64; 2]>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.iter().zip(b).all(|(a, b)| (a - b).abs() <= a * 1e-4),
        (None, None) => true,
        _ => false,
    }
}

type Phases = (Vec<Phase>, Option<String>);

/// Builds volumes from images of one orientation. The error may carry a reason to show.
fn build_phases(block: &Block) -> Result<Phases, Option<&'static str>> {
    let spacing = block.frames[0].spacing.ok_or(None)?;
    if block.format.is_color() || block.frames[0].pose.is_none() {
        return Err(None);
    }
    let depth = |frame: &Frame| frame.pose.map_or(0.0, |pose| pose.depth());
    let mut frames = block.frames.clone();
    frames.sort_by(|a, b| {
        depth(a)
            .total_cmp(&depth(b))
            .then(a.instance.cmp(&b.instance))
            .then(a.index.cmp(&b.index))
    });

    // Images at the same position are repeats: contrast phases, echoes or time points.
    let mut positions: Vec<Vec<Frame>> = Vec::new();
    for frame in frames {
        match positions.last_mut() {
            Some(same) if depth(&frame) - depth(&same[0]) < 1e-3 => same.push(frame),
            _ => positions.push(vec![frame]),
        }
    }
    if positions.len() < MIN_SLICES {
        return Err(None);
    }
    let repeats = positions.iter().map(Vec::len).min().unwrap_or(1);
    let dropped: usize = positions.iter().map(|same| same.len() - repeats).sum();

    let mut notes = Vec::new();
    if dropped > 0 {
        notes.push(format!("{dropped} repeated slices were left out"));
    }
    let mut phases = Vec::with_capacity(repeats);
    for repeat in 0..repeats {
        let frames: Vec<Frame> = positions.iter().map(|same| same[repeat].clone()).collect();
        let poses: Vec<Pose> = frames.iter().filter_map(|frame| frame.pose).collect();
        let layout = check_spacing(&poses, spacing[0].max(spacing[1])).map_err(Some)?;
        let slices = match layout {
            Spacing::Even => frames.len(),
            Spacing::Uneven { slices } => {
                if repeat == 0 {
                    notes.push("Uneven slice spacing, gaps are interpolated".into());
                }
                slices
            }
        };
        let grid = Grid::new(
            block.format.columns,
            block.format.rows,
            slices,
            spacing,
            poses[0],
            poses[poses.len() - 1],
        );
        phases.push(Phase {
            frames,
            spacing: layout,
            grid,
        });
    }
    Ok((phases, (!notes.is_empty()).then(|| notes.join(". "))))
}

/// How a volume's values are packed into 16 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Packing {
    /// Values are kept exactly, minus a constant.
    Exact { shift: i64, scale: Scale },
    /// Images use different scales, so values are converted to a common one.
    Converted { scale: Scale },
    /// Values are too wide to know the range in advance.
    Unknown,
}

impl Packing {
    pub fn new(format: &Format, frames: &[Frame]) -> Self {
        let [slope, intercept] = frames[0].rescale;
        if format.bits_stored > 16 {
            return Self::Unknown;
        }
        if frames
            .iter()
            .all(|frame| frame.rescale == [slope, intercept])
        {
            let shift = if format.signed || format.bits_stored < 16 {
                0
            } else {
                32768
            };
            return Self::Exact {
                shift,
                scale: Scale {
                    scale: slope,
                    offset: intercept + shift as f64 * slope,
                },
            };
        }
        let range = format.value_range();
        let reals = frames
            .iter()
            .flat_map(|frame| range.map(|raw| raw as f64 * frame.rescale[0] + frame.rescale[1]));
        let (low, high) = reals.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), real| {
            (low.min(real), high.max(real))
        });
        Self::Converted {
            scale: Scale::covering(low, high),
        }
    }
}

/// An opened file, ready to decode frames.
pub struct Decoder {
    object: DefaultDicomObject,
    pub format: Format,
}

impl Decoder {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let object = dicom_object::open_file(path).map_err(|_| Error::Unreadable)?;
        Self::from_object(object)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let object =
            dicom_object::from_reader(Cursor::new(bytes)).map_err(|_| Error::Unreadable)?;
        Self::from_object(object)
    }

    pub fn open_source(source: &Source) -> Result<Self, Error> {
        match source {
            Source::File(path) => Self::open(path),
            Source::Memory { bytes, .. } => Self::from_bytes(bytes),
        }
    }

    fn from_object(object: DefaultDicomObject) -> Result<Self, Error> {
        let format = Format::read(&object).ok_or(Error::Incomplete)?;
        Ok(Self { object, format })
    }

    /// Decodes a gray frame, converting every value with `convert`.
    pub fn gray<T>(&self, index: u32, convert: impl Fn(i64) -> T) -> Result<Vec<T>, Error> {
        let raw = self.raw_frame(index)?;
        let convert = |value| convert(self.format.interpret(value));
        let values: Vec<T> = match raw.sample_bytes {
            1 => raw.bytes.iter().map(|&byte| convert(byte.into())).collect(),
            2 => raw
                .bytes
                .as_chunks()
                .0
                .iter()
                .map(|&bytes| convert(u16::from_le_bytes(bytes).into()))
                .collect(),
            _ => raw
                .bytes
                .as_chunks()
                .0
                .iter()
                .map(|&bytes| convert(u32::from_le_bytes(bytes).into()))
                .collect(),
        };
        Ok(values)
    }

    /// Decodes a colour frame to interleaved 8-bit RGB.
    pub fn rgb(&self, index: u32) -> Result<Vec<u8>, Error> {
        let pixels = self.format.pixels();
        if self.format.photometric == "PALETTE COLOR" {
            let palette = self.palette()?;
            let indices = self.gray(index, |value| value)?;
            return Ok(indices
                .iter()
                .flat_map(|&value| palette.color(value))
                .collect());
        }
        let raw = self.raw_frame(index)?;
        let shift = self.format.bits_stored.saturating_sub(8);
        let bytes: Cow<[u8]> = if raw.sample_bytes == 1 {
            raw.bytes
        } else {
            raw.bytes
                .as_chunks()
                .0
                .iter()
                .map(|&bytes| (u16::from_le_bytes(bytes) >> shift) as u8)
                .collect()
        };
        let convert = |[y, cb, cr]: [u8; 3]| {
            if raw.ybr {
                ybr_to_rgb(y, cb, cr)
            } else {
                [y, cb, cr]
            }
        };
        if raw.subsampled {
            let (pairs, _) = bytes.as_chunks();
            return Ok(pairs
                .iter()
                .flat_map(|&[y0, y1, cb, cr]| [ybr_to_rgb(y0, cb, cr), ybr_to_rgb(y1, cb, cr)])
                .flatten()
                .take(pixels * 3)
                .collect());
        }
        if raw.planar {
            return Ok((0..pixels)
                .flat_map(|i| convert([bytes[i], bytes[pixels + i], bytes[2 * pixels + i]]))
                .collect());
        }
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .flat_map(|&pixel| convert(pixel))
            .collect())
    }

    /// Pixels covered by graphics or text that is stored apart from the image.
    pub fn overlay(&self) -> Option<Vec<bool>> {
        let (columns, rows) = (self.format.columns, self.format.rows);
        let mut mask = vec![false; columns * rows];
        for group in (0x6000..=0x601E).step_by(2) {
            let find = |element| self.object.get(Tag(group, element));
            let size = |element| find(element)?.to_int::<usize>().ok();
            let (Some(height), Some(width), Some(data)) =
                (size(0x0010), size(0x0011), find(0x3000))
            else {
                continue;
            };
            let Ok(data) = data.to_bytes() else {
                continue;
            };
            // The position of the first overlay pixel, as row and column starting at 1.
            let origin = find(0x0050).and_then(|element| element.to_multi_int::<i64>().ok());
            let (top, left) = match origin.as_deref() {
                Some(&[row, column, ..]) => (row - 1, column - 1),
                _ => (0, 0),
            };
            for bit in 0..(width * height).min(data.len() * 8) {
                if data[bit / 8] >> (bit % 8) & 1 == 0 {
                    continue;
                }
                let column = (bit % width) as i64 + left;
                let row = (bit / width) as i64 + top;
                if (0..columns as i64).contains(&column) && (0..rows as i64).contains(&row) {
                    mask[row as usize * columns + column as usize] = true;
                }
            }
        }
        mask.contains(&true).then_some(mask)
    }

    /// Uncompressed little-endian samples of one frame, checked to be complete.
    fn raw_frame(&self, index: u32) -> Result<RawFrame<'_>, Error> {
        let format = &self.format;
        let samples = format.pixels() * format.samples;
        let allocated = format.bits_allocated.div_ceil(8) as usize;
        let ybr = format.photometric.starts_with("YBR_FULL");
        let syntax = self.object.meta().transfer_syntax();
        let encapsulated = matches!(
            self.object
                .get(tags::PIXEL_DATA)
                .map(|element| element.value()),
            Some(Value::PixelSequence(_))
        );

        let mut frame = if !encapsulated {
            let subsampled = format.photometric == "YBR_FULL_422";
            let size = if subsampled {
                format.pixels() * 2 * allocated
            } else {
                samples * allocated
            };
            let bytes = if format.bits_allocated == 1 {
                Cow::Owned(self.single_bits(index)?)
            } else {
                let start = size * index as usize;
                slice_range(self.native_bytes()?, start, size).ok_or(Error::Incomplete)?
            };
            return Ok(RawFrame {
                bytes,
                sample_bytes: allocated,
                planar: format.planar && format.samples == 3,
                ybr,
                subsampled,
            });
        } else {
            RawFrame {
                bytes: Cow::Borrowed(&[]),
                sample_bytes: allocated,
                planar: false,
                ybr: false,
                subsampled: false,
            }
        };

        // JPEG-LS and JPEG 2000 go straight to their decoders, the rest through dicom-pixeldata.
        match syntax {
            "1.2.840.10008.1.2.4.80" | "1.2.840.10008.1.2.4.81" => {
                let data = self
                    .object
                    .frame_pixel_data(index)
                    .ok_or(Error::Incomplete)?;
                let (info, pixels) =
                    codecsls::jpegls::decode(&data).map_err(|_| Error::Incomplete)?;
                frame.sample_bytes = info.bytes_per_sample();
                frame.bytes = pixels.into();
                frame.ybr = ybr;
            }
            "1.2.840.10008.1.2.4.90"
            | "1.2.840.10008.1.2.4.91"
            | "1.2.840.10008.1.2.4.201"
            | "1.2.840.10008.1.2.4.202"
            | "1.2.840.10008.1.2.4.203" => {
                let data = self
                    .object
                    .frame_pixel_data(index)
                    .ok_or(Error::Incomplete)?;
                frame.sample_bytes = 4;
                frame.bytes = decode_jpeg2000(&data, format.samples)?.into();
            }
            _ => {
                let decoded = self
                    .object
                    .decode_pixel_data_frame(index)
                    .map_err(|_| Error::Unsupported(syntax_name(syntax)))?;
                frame.bytes = decoded.into_data().into();
                if frame.bytes.len() == samples {
                    frame.sample_bytes = 1;
                }
                // JPEG decoding already converts to RGB, run-length decoding does not.
                frame.ybr = ybr && syntax == "1.2.840.10008.1.2.5";
            }
        }
        if frame.bytes.len() < samples * frame.sample_bytes {
            return Err(Error::Incomplete);
        }
        if frame.sample_bytes == 4 && format.samples == 3 {
            // Colour is handled as 16-bit samples.
            frame.bytes = frame
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|bytes| [bytes[0], bytes[1]])
                .collect();
            frame.sample_bytes = 2;
        }
        Ok(frame)
    }

    /// All uncompressed pixel data, without copying when possible.
    fn native_bytes(&self) -> Result<Cow<'_, [u8]>, Error> {
        let element = self.object.get(tags::PIXEL_DATA).ok_or(Error::Incomplete)?;
        match element.value() {
            Value::Primitive(PrimitiveValue::U8(bytes)) => Ok(Cow::Borrowed(bytes)),
            #[cfg(target_endian = "little")]
            Value::Primitive(PrimitiveValue::U16(words)) => {
                Ok(Cow::Borrowed(bytemuck::cast_slice(words)))
            }
            value => value.to_bytes().map_err(|_| Error::Incomplete),
        }
    }

    /// Expands packed one-bit pixels to bytes of 0 or 1.
    fn single_bits(&self, index: u32) -> Result<Vec<u8>, Error> {
        let data = self.native_bytes()?;
        let count = self.format.pixels() * self.format.samples;
        let start = count * index as usize;
        (start..start + count)
            .map(|bit| data.get(bit / 8).map(|byte| byte >> (bit % 8) & 1))
            .collect::<Option<_>>()
            .ok_or(Error::Incomplete)
    }

    fn palette(&self) -> Result<Palette, Error> {
        let channel = |descriptor: Tag, data: Tag| {
            let descriptor = self.object.get(descriptor)?.to_multi_int::<i32>().ok()?;
            let &[count, first, bits] = descriptor.as_slice() else {
                return None;
            };
            let count = if count == 0 {
                65536
            } else {
                (count & 0xFFFF) as usize
            };
            let data = self.object.get(data)?.to_bytes().ok()?;
            let table: Vec<u8> = if bits == 16 && data.len() >= count * 2 {
                data.as_chunks::<2>().0.iter().map(|word| word[1]).collect()
            } else {
                data.into_owned()
            };
            (!table.is_empty()).then_some((i64::from(first), table))
        };
        let red = channel(
            tags::RED_PALETTE_COLOR_LOOKUP_TABLE_DESCRIPTOR,
            tags::RED_PALETTE_COLOR_LOOKUP_TABLE_DATA,
        );
        let green = channel(
            tags::GREEN_PALETTE_COLOR_LOOKUP_TABLE_DESCRIPTOR,
            tags::GREEN_PALETTE_COLOR_LOOKUP_TABLE_DATA,
        );
        let blue = channel(
            tags::BLUE_PALETTE_COLOR_LOOKUP_TABLE_DESCRIPTOR,
            tags::BLUE_PALETTE_COLOR_LOOKUP_TABLE_DATA,
        );
        match (red, green, blue) {
            (Some(red), Some(green), Some(blue)) => Ok(Palette {
                channels: [red, green, blue],
            }),
            _ => Err(Error::Unsupported("palette".into())),
        }
    }
}

struct RawFrame<'a> {
    bytes: Cow<'a, [u8]>,
    sample_bytes: usize,
    /// All red, then all green, then all blue samples.
    planar: bool,
    ybr: bool,
    /// Two pixels share their colour: Y0 Y1 Cb Cr.
    subsampled: bool,
}

struct Palette {
    channels: [(i64, Vec<u8>); 3],
}

impl Palette {
    fn color(&self, index: i64) -> [u8; 3] {
        [0, 1, 2].map(|channel| {
            let (first, table) = &self.channels[channel];
            table[(index - first).clamp(0, table.len() as i64 - 1) as usize]
        })
    }
}

fn slice_range(data: Cow<'_, [u8]>, start: usize, size: usize) -> Option<Cow<'_, [u8]>> {
    match data {
        Cow::Borrowed(data) => data.get(start..start + size).map(Cow::Borrowed),
        Cow::Owned(data) => data
            .get(start..start + size)
            .map(|part| Cow::Owned(part.to_vec())),
    }
}

/// Decodes to interleaved little-endian 32-bit samples.
fn decode_jpeg2000(data: &[u8], samples: usize) -> Result<Vec<u8>, Error> {
    // Skip any JP2 wrapper and the padding after the end marker, which strict decoding rejects.
    let start = data
        .windows(4)
        .position(|bytes| bytes == [0xFF, 0x4F, 0xFF, 0x51])
        .ok_or(Error::Incomplete)?;
    let end = data
        .windows(2)
        .rposition(|bytes| bytes == [0xFF, 0xD9])
        .ok_or(Error::Incomplete)?;
    let stream = data.get(start..end + 2).ok_or(Error::Incomplete)?;
    let image =
        decode_codestream(stream, &DecodeOptions::default()).map_err(|_| Error::Incomplete)?;
    let components = image.components();
    if components.len() < samples {
        return Err(Error::Incomplete);
    }
    let planes: Vec<Vec<i32>> = components[..samples]
        .iter()
        .map(|component| match component.samples() {
            TypedSamples::Signed(values) => values.iter().map(|&value| value as i32).collect(),
            TypedSamples::Unsigned(values) => values.iter().map(|&value| value as i32).collect(),
        })
        .collect();
    if planes.iter().any(|plane| plane.len() != planes[0].len()) {
        return Err(Error::Unsupported("subsampled JPEG 2000".into()));
    }
    Ok((0..planes[0].len())
        .flat_map(|pixel| planes.iter().map(move |plane| plane[pixel]))
        .flat_map(i32::to_le_bytes)
        .collect())
}

fn ybr_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (f32::from(y), f32::from(cb) - 128.0, f32::from(cr) - 128.0);
    [
        y + 1.402 * cr,
        y - 0.344_136 * cb - 0.714_136 * cr,
        y + 1.772 * cb,
    ]
    .map(|value| value.round().clamp(0.0, 255.0) as u8)
}

fn syntax_name(uid: &str) -> String {
    match uid {
        "1.2.840.10008.1.2.4.51" => "12-bit JPEG".into(),
        "1.2.840.10008.1.2.5" => "run-length encoding".into(),
        other => other.trim_end_matches('\0').into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format(bits_stored: u32, signed: bool) -> Format {
        Format {
            columns: 2,
            rows: 2,
            samples: 1,
            bits_allocated: 16,
            bits_stored,
            high_bit: bits_stored - 1,
            signed,
            planar: false,
            photometric: "MONOCHROME2".into(),
        }
    }

    #[test]
    fn stored_bits_are_masked_and_signed() {
        assert_eq!(format(12, true).interpret(0xF800), -2048);
        assert_eq!(format(12, true).interpret(0x07FF), 2047);
        assert_eq!(format(12, false).interpret(0xF800), 2048);
        assert_eq!(format(16, false).interpret(65535), 65535);
        assert_eq!(format(16, true).interpret(65535), -1);
        assert_eq!(format(16, false).value_range(), [0, 65535]);
        assert_eq!(format(12, true).value_range(), [-2048, 2047]);
    }

    #[test]
    fn names_and_dates_are_readable() {
        assert_eq!(person_name("Doe^Jane^Q"), "Doe, Jane Q");
        assert_eq!(person_name("Doe"), "Doe");
        assert_eq!(person_name(""), "Unnamed patient");
        assert_eq!(pretty_date("20240131"), "2024-01-31");
    }

    #[test]
    fn gray_ybr_stays_gray() {
        assert_eq!(ybr_to_rgb(90, 128, 128), [90, 90, 90]);
        assert_eq!(ybr_to_rgb(76, 85, 255), [254, 0, 0]);
    }
}
