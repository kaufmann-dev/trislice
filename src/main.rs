#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{path::PathBuf, sync::Arc};

use trislice::{app::App, render::wanted_features};

fn main() -> std::process::ExitCode {
    let paths: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    match run(paths) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Trislice could not start: {error}");
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("Trislice could not start")
                .set_description(format!(
                    "{error}\n\nTrislice needs a graphics driver with Vulkan, Metal, DirectX 12 \
                     or OpenGL ES 3."
                ))
                .show();
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(paths: Vec<PathBuf>) -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png"))
        .expect("the bundled icon is a valid PNG");
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Trislice")
            .with_app_id("trislice")
            .with_inner_size([1280.0, 860.0])
            .with_min_inner_size([820.0, 560.0])
            .with_icon(icon),
        renderer: eframe::Renderer::Wgpu,
        centered: true,
        ..Default::default()
    };
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    // Scans can be large, so ask for everything the graphics card offers.
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("Trislice"),
        required_features: wanted_features(adapter),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    options.wgpu_options.wgpu_setup = setup.into();
    eframe::run_native(
        "Trislice",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, paths)?))),
    )
}
