//! Background work. One job runs at a time, and starting another cancels it.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crossbeam_channel::{Receiver, Sender, unbounded};

use crate::{
    dicom::{
        Content, Decoder, Error, Frame, Packing, Phase, Scan, Series, Source, guarded, scan,
        scan_bytes,
    },
    geometry::{Grid, Spacing},
    volume::{Bricks, Scale, Slice, Window, resample},
};

pub enum Event {
    Scanned(Scan),
    /// A volume is about to fill in. Its window is known from the first slice.
    VolumeStarted {
        grid: Box<Grid>,
        scale: Scale,
        window: Window,
    },
    Slice {
        index: usize,
        data: Slice,
    },
    VolumeFinished(Bricks),
    Image {
        index: usize,
        image: Image,
    },
    /// Images that could not be decoded. They stay blank.
    Damaged(usize),
    Failed(String),
}

/// A decoded picture of a stack.
#[derive(Clone)]
pub struct Image {
    pub columns: usize,
    pub rows: usize,
    /// Pixel height divided by pixel width.
    pub aspect: f64,
    pub pixels: Pixels,
    /// Pixels to draw in white on top, in the size of the image.
    pub overlay: Option<Arc<[bool]>>,
}

#[derive(Clone)]
pub enum Pixels {
    Gray {
        values: Slice,
        scale: Scale,
        window: Window,
        inverted: bool,
    },
    Rgb(Arc<[u8]>),
}

type Wake = Arc<dyn Fn() + Send + Sync>;

pub struct Loader {
    sender: Sender<(u64, Event)>,
    receiver: Receiver<(u64, Event)>,
    wake: Wake,
    job: u64,
    cancelled: Arc<AtomicBool>,
    found: Arc<AtomicUsize>,
}

impl Loader {
    /// `wake` is called from other threads whenever an event is waiting.
    pub fn new(wake: impl Fn() + Send + Sync + 'static) -> Self {
        let (sender, receiver) = unbounded();
        Self {
            sender,
            receiver,
            wake: Arc::new(wake),
            job: 0,
            cancelled: Arc::default(),
            found: Arc::default(),
        }
    }

    /// The next event of the current job. Leftovers of cancelled jobs are dropped.
    pub fn poll(&self) -> Option<Event> {
        self.receiver
            .try_iter()
            .find_map(|(job, event)| (job == self.job).then_some(event))
    }

    /// Like [`Self::poll`], but waits for the job to send something.
    pub fn wait(&self) -> Option<Event> {
        loop {
            let (job, event) = self.receiver.recv().ok()?;
            if job == self.job {
                return Some(event);
            }
        }
    }

    /// DICOM files found by the running scan.
    pub fn found(&self) -> usize {
        self.found.load(Ordering::Relaxed)
    }

    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.job += 1;
    }

    pub fn scan(&mut self, paths: Vec<PathBuf>) {
        let job = self.start();
        self.found = Arc::default();
        let found = self.found.clone();
        std::thread::spawn(move || {
            if let Some(result) = scan(&paths, &job.cancelled, &found) {
                job.send(Event::Scanned(result));
            }
        });
    }

    pub fn scan_memory(&mut self, name: &'static str, bytes: &'static [u8]) {
        let job = self.start();
        self.found = Arc::default();
        std::thread::spawn(move || {
            let result = scan_bytes(name, bytes);
            if !job.is_cancelled() {
                job.send(Event::Scanned(result));
            }
        });
    }

    /// Loads a series. `phase` picks one of the repeats of a volume.
    pub fn load(&mut self, series: &Series, phase: usize) {
        let job = self.start();
        let series = series.clone();
        std::thread::spawn(move || {
            let result = match &series.content {
                Content::Volume(phases) => load_volume(&job, &series, &phases[phase]),
                Content::Stack(frames) => load_stack(&job, &series, frames),
                Content::Report { .. } => Ok(()),
            };
            if let Err(error) = result {
                job.send(Event::Failed(error.to_string()));
            }
        });
    }

    fn start(&mut self) -> Job {
        self.cancel();
        self.cancelled = Arc::default();
        Job {
            id: self.job,
            sender: self.sender.clone(),
            wake: self.wake.clone(),
            cancelled: self.cancelled.clone(),
        }
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.cancel();
    }
}

struct Job {
    id: u64,
    sender: Sender<(u64, Event)>,
    wake: Wake,
    cancelled: Arc<AtomicBool>,
}

impl Job {
    fn send(&self, event: Event) {
        if self.sender.send((self.id, event)).is_ok() {
            (self.wake)();
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Opens sources on demand. A source that holds several frames is opened once and shared.
struct Files {
    shared: HashMap<Source, OnceLock<Option<Arc<Decoder>>>>,
}

impl Files {
    fn new(frames: &[Frame]) -> Self {
        let mut counts: HashMap<&Source, usize> = HashMap::new();
        for frame in frames {
            *counts.entry(&frame.source).or_default() += 1;
        }
        Self {
            shared: counts
                .into_iter()
                .filter(|&(_, count)| count > 1)
                .map(|(source, _)| (source.clone(), OnceLock::new()))
                .collect(),
        }
    }

    fn open(&self, source: &Source) -> Result<Arc<Decoder>, Error> {
        match self.shared.get(source) {
            Some(slot) => slot
                .get_or_init(|| guarded(|| Decoder::open_source(source)).ok().map(Arc::new))
                .clone()
                .ok_or(Error::Unreadable),
            None => Decoder::open_source(source).map(Arc::new),
        }
    }
}

/// Runs `work` on all cores for every index, starting at `first` and moving outward.
/// Returns how many failed, or the first error when nothing succeeded.
fn outward(
    job: &Job,
    count: usize,
    first: usize,
    work: impl Fn(usize) -> Result<(), Error> + Sync,
) -> Result<usize, Error> {
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|index| index.abs_diff(first));
    let next = AtomicUsize::new(0);
    let failures = Mutex::new((0, None));
    rayon::scope(|scope| {
        for _ in 0..rayon::current_num_threads() {
            scope.spawn(|_| {
                while !job.is_cancelled() {
                    let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        return;
                    };
                    if let Err(error) = guarded(|| work(index))
                        && let Ok(mut failures) = failures.lock()
                    {
                        failures.0 += 1;
                        failures.1.get_or_insert(error);
                    }
                }
            });
        }
    });
    let (failed, error) = failures
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match error {
        Some(error) if failed == count => Err(error),
        _ => Ok(failed),
    }
}

fn load_volume(job: &Job, series: &Series, phase: &Phase) -> Result<(), Error> {
    let frames = &phase.frames;
    let count = frames.len();
    let pixels = phase.grid.dims[0] * phase.grid.dims[1];
    let files = Files::new(frames);
    let decode = |index: usize, convert: &(dyn Fn(i64) -> i16 + Sync)| -> Result<Slice, Error> {
        let frame = &frames[index];
        let slice: Slice = files
            .open(&frame.source)?
            .gray(frame.index, convert)?
            .into();
        (slice.len() >= pixels)
            .then_some(slice)
            .ok_or(Error::Incomplete)
    };

    let packing = Packing::new(&series.format, frames);
    let (scale, wide) = match packing {
        Packing::Exact { scale, .. } | Packing::Converted { scale } => (scale, None),
        Packing::Unknown => {
            let (scale, slices) = load_wide(job, frames, &files)?;
            (scale, Some(slices))
        }
    };
    let pack = |index: usize| -> Result<Slice, Error> {
        match (&packing, &wide) {
            (Packing::Exact { shift, .. }, _) => decode(index, &|raw| (raw - shift) as i16),
            (_, Some(slices)) => slices[index].clone().ok_or(Error::Incomplete),
            _ => {
                let [slope, intercept] = frames[index].rescale;
                decode(index, &|raw| {
                    scale.to_stored(raw as f64 * slope + intercept)
                })
            }
        }
    };
    let padding = series.padding.and_then(|raw| match packing {
        Packing::Exact { shift, .. } => i16::try_from(raw - shift).ok(),
        _ => None,
    });
    let start = |first: Option<&Slice>| {
        let window = series.window.unwrap_or_else(|| {
            first.map_or(
                Window {
                    center: scale.offset,
                    width: scale.scale * 65534.0,
                },
                |slice| Window::automatic(slice, scale, padding),
            )
        });
        job.send(Event::VolumeStarted {
            grid: Box::new(phase.grid.clone()),
            scale,
            window,
        });
    };

    let loaded: Vec<OnceLock<Slice>> = (0..count).map(|_| OnceLock::new()).collect();
    let middle = count / 2;
    let uneven = matches!(phase.spacing, Spacing::Uneven { .. });
    if !uneven {
        // The first slice alone decides the window, so everything after it can be shown directly.
        if let Ok(slice) = guarded(|| pack(middle)) {
            let _ = loaded[middle].set(slice);
        }
        start(loaded[middle].get());
    }
    let failed = outward(job, count, middle, |index| {
        let slice = match loaded[index].get() {
            Some(slice) => slice.clone(),
            None => {
                let slice = pack(index)?;
                let _ = loaded[index].set(slice.clone());
                slice
            }
        };
        if !uneven {
            job.send(Event::Slice { index, data: slice });
        }
        Ok(())
    })?;
    if job.is_cancelled() {
        return Ok(());
    }

    // Damaged slices become empty ones, so that the rest of the volume stays usable.
    let lowest = loaded
        .iter()
        .filter_map(|slot| slot.get()?.iter().min().copied())
        .min()
        .unwrap_or(0);
    let blank: Slice = vec![lowest; pixels].into();
    let mut slices: Vec<Slice> = Vec::with_capacity(count);
    for (index, slot) in loaded.into_iter().enumerate() {
        slices.push(slot.into_inner().unwrap_or_else(|| {
            if !uneven {
                job.send(Event::Slice {
                    index,
                    data: blank.clone(),
                });
            }
            blank.clone()
        }));
    }
    if uneven {
        let depths: Vec<f64> = frames
            .iter()
            .filter_map(|frame| frame.pose.map(|pose| pose.depth()))
            .collect();
        slices = resample(&slices, &depths, phase.grid.dims[2]);
        start(slices.get(slices.len() / 2));
        for (index, data) in slices.iter().cloned().enumerate() {
            job.send(Event::Slice { index, data });
        }
    }
    if failed > 0 {
        job.send(Event::Damaged(failed));
    }
    job.send(Event::VolumeFinished(Bricks::new(phase.grid.dims, &slices)));
    Ok(())
}

/// Loads values wider than 16 bits, then scales them to the range that is really used.
fn load_wide(
    job: &Job,
    frames: &[Frame],
    files: &Files,
) -> Result<(Scale, Vec<Option<Slice>>), Error> {
    let slots: Vec<OnceLock<Vec<f32>>> = frames.iter().map(|_| OnceLock::new()).collect();
    outward(job, frames.len(), 0, |index| {
        let frame = &frames[index];
        let [slope, intercept] = frame.rescale;
        let values = files
            .open(&frame.source)?
            .gray(frame.index, |raw| (raw as f64 * slope + intercept) as f32)?;
        let _ = slots[index].set(values);
        Ok(())
    })?;
    let (low, high) = slots
        .iter()
        .filter_map(OnceLock::get)
        .flatten()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &value| {
            (low.min(value), high.max(value))
        });
    let scale = Scale::covering(low.into(), high.into());
    let slices = slots
        .into_iter()
        .map(|slot| {
            let values = slot.into_inner()?;
            Some(
                values
                    .iter()
                    .map(|&value| scale.to_stored(value.into()))
                    .collect(),
            )
        })
        .collect();
    Ok((scale, slices))
}

fn load_stack(job: &Job, series: &Series, frames: &[Frame]) -> Result<(), Error> {
    let files = Files::new(frames);
    let failed = outward(job, frames.len(), 0, |index| {
        let frame = &frames[index];
        let decoder = files.open(&frame.source)?;
        let format = &decoder.format;
        let pixels = if format.is_color() {
            let rgb = decoder.rgb(frame.index)?;
            if rgb.len() < format.columns * format.rows * 3 {
                return Err(Error::Incomplete);
            }
            Pixels::Rgb(rgb.into())
        } else {
            let [slope, intercept] = frame.rescale;
            let (scale, values): (Scale, Slice) =
                match Packing::new(format, std::slice::from_ref(frame)) {
                    Packing::Exact { shift, scale } => (
                        scale,
                        decoder
                            .gray(frame.index, |raw| (raw - shift) as i16)?
                            .into(),
                    ),
                    _ => {
                        let real = decoder
                            .gray(frame.index, |raw| (raw as f64 * slope + intercept) as f32)?;
                        let low = real.iter().copied().fold(f32::INFINITY, f32::min);
                        let high = real.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let scale = Scale::covering(low.into(), high.into());
                        (
                            scale,
                            real.iter()
                                .map(|&value| scale.to_stored(value.into()))
                                .collect(),
                        )
                    }
                };
            if values.len() < format.columns * format.rows {
                return Err(Error::Incomplete);
            }
            let window = series
                .window
                .unwrap_or_else(|| Window::automatic(&values, scale, None));
            Pixels::Gray {
                values,
                scale,
                window,
                inverted: format.is_inverted(),
            }
        };
        let image = Image {
            columns: format.columns,
            rows: format.rows,
            aspect: frame.spacing.map_or(1.0, |[row, column]| row / column),
            pixels,
            overlay: decoder.overlay().map(Into::into),
        };
        job.send(Event::Image { index, image });
        Ok(())
    })?;
    if failed > 0 && !job.is_cancelled() {
        job.send(Event::Damaged(failed));
    }
    Ok(())
}
