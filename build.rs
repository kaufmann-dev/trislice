fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico")
            .set("ProductName", "Trislice")
            .set(
                "FileDescription",
                "Fast, minimal DICOM viewer with 3D MPR and volume rendering",
            )
            .set("OriginalFilename", "trislice.exe")
            .set("InternalName", "trislice")
            .set("LegalCopyright", "Copyright David Kaufmann");
        res.compile()
            .expect("failed to compile Windows icon and version resources");
    }
}
