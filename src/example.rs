//! Built-in example human skull CT scan (Visible Human Male CT head).

pub const NAME: &str = "example-skull";
pub const DICOM: &[u8] = include_bytes!("../assets/example-skull.dcm");
pub const ATTRIBUTION: &str =
    "Courtesy of the U.S. National Library of Medicine (resampled subset; not endorsed by NLM).";
