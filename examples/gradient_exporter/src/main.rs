use clap::Parser;

use log::LevelFilter;
use log::info;
use log::warn;

use std::fs::File;
use std::io::Cursor;
use std::io::Read;
use std::path::PathBuf;

// use brush_process::process;
use brush_serde::import::{SplatMessage, load_splat_from_ply};
use burn::backend::wgpu::WgpuDevice;
use serde_ply::DeserializeError;

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Options {
    #[arg(short, long)]
    input: PathBuf,
}

async fn load_ply(path: PathBuf, device: WgpuDevice) -> Result<SplatMessage, DeserializeError> {
    info!("loading {:?}", path);
    let mut file = File::open(path)?;
    let mut file_contents = Vec::new();
    file.read_to_end(&mut file_contents)?;
    let cursor = Cursor::new(file_contents);
    load_splat_from_ply(cursor, None, device).await
}

#[tokio::main]
async fn main() {
    env_logger::Builder::from_default_env()
        .target(env_logger::Target::Stdout)
        .format_timestamp_micros()
        .filter(None, LevelFilter::Info)
        .parse_default_env()
        .init();

    let options = Options::parse();

    let device = WgpuDevice::DefaultDevice;

    let data = load_ply(options.input, device).await.unwrap();

    info!("means {:?}", data.splats.means.val().shape());
    info!("rotation {:?}", data.splats.rotation.val().shape());
    info!("log_scales {:?}", data.splats.log_scales.val().shape());
    info!("sh_coeffs {:?}", data.splats.sh_coeffs.val().shape());
    info!("raw_opacity {:?}", data.splats.raw_opacity.val().shape());

    assert!(!data.splats.means.val().is_require_grad());
    assert!(!data.splats.rotation.val().is_require_grad());
    assert!(!data.splats.log_scales.val().is_require_grad());
    assert!(!data.splats.sh_coeffs.val().is_require_grad());
    assert!(!data.splats.raw_opacity.val().is_require_grad());

    warn!("DONE");
}
