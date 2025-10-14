use burn::tensor::ops::FloatTensor;
use clap::Parser;

use log::LevelFilter;
use log::info;
use log::warn;

use std::fs::File;
use std::io::Cursor;
use std::io::Read;
use std::path::PathBuf;

use brush_serde::import::{SplatMessage, load_splat_from_ply};
use serde_ply::DeserializeError;

use brush_render::{
    MainBackend, SplatForward,
    camera::{Camera, focal_to_fov, fov_to_focal},
    gaussian_splats::Splats,
    render_aux::RenderAux,
};

use brush_render_bwd::burn_glue::SplatForwardDiff;

use image::DynamicImage;

use glam::Quat;
use glam::Vec3;

use anyhow::Result;
use anyhow::bail;

use burn::{backend::Autodiff, backend::wgpu::WgpuDevice, prelude::*, tensor::*};

type DiffBackend = Autodiff<MainBackend>;

fn parse_vec3(str: &str) -> Result<Vec3> {
    let parts: Vec<f32> = str
        .split(',')
        .map(str::trim)
        .map(|num| num.parse::<f32>().expect("failed to parse float"))
        .collect();

    if parts.len() != 3 {
        bail!("expected 3 comma-separated floats, got {}", parts.len())
    }

    Ok(Vec3 {
        x: parts[0],
        y: parts[1],
        z: parts[2],
    })
}

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Options {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long)]
    output: PathBuf,

    #[arg(short, long, default_value_t = 1024)]
    width: u32,

    #[arg(short, long, default_value_t = 1024)]
    height: u32,

    #[arg(short, long, default_value_t = 40.0)]
    fov: f64,

    #[clap(short, long, default_value = "0,0,-4", allow_hyphen_values = true, value_parser = parse_vec3)]
    position: Vec3,

    #[clap(short, long, default_value = "0,0,0", allow_hyphen_values = true, value_parser = parse_vec3)]
    center: Vec3,

    #[clap(short, long, default_value = "0,1,0", allow_hyphen_values = true, value_parser = parse_vec3)]
    up: Vec3,
}

async fn load_ply(path: PathBuf, device: &WgpuDevice) -> Result<SplatMessage, DeserializeError> {
    info!("loading {:?}", path);
    let mut file = File::open(path)?;
    let mut file_contents = Vec::new();
    file.read_to_end(&mut file_contents)?;
    let cursor = Cursor::new(file_contents);
    load_splat_from_ply(cursor, None, device.clone()).await
}

fn render_splats<B>(
    splats: Splats<B>,
    width: u32,
    height: u32,
    position: Vec3,
    center: Vec3,
    up: Vec3,
    fov: f64,
) -> (FloatTensor<B>, RenderAux<B>)
where
    B: Backend + SplatForward<B>,
{
    let fov = std::f64::consts::PI * fov / 180.0;
    let focal = fov_to_focal(fov, width);
    let fov_x = focal_to_fov(focal, width);
    let fov_y = focal_to_fov(focal, height);
    let rotation = Quat::look_at_lh(position.clone(), center, up);
    let camera = Camera::new(position, rotation, fov_x, fov_y, glam::vec2(0.5, 0.5));

    let ret = B::render_splats(
        &camera,
        glam::uvec2(width, height),
        splats.means.val().into_primitive().tensor(),
        splats.log_scales.val().into_primitive().tensor(),
        splats.rotation.val().into_primitive().tensor(),
        splats.sh_coeffs.val().into_primitive().tensor(),
        splats.raw_opacity.val().into_primitive().tensor(),
        glam::Vec3::ZERO,
        true,
    );

    ret
}

fn render_splats_diff<B>(
    splats: Splats<B>,
    width: u32,
    height: u32,
    position: Vec3,
    center: Vec3,
    up: Vec3,
    fov: f64,
) where
    B: Backend + SplatForward<B> + brush_render_bwd::burn_glue::SplatBackwardOps<B>,
{
    let fov = std::f64::consts::PI * fov / 180.0;
    let focal = fov_to_focal(fov, width);
    let fov_x = focal_to_fov(focal, width);
    let fov_y = focal_to_fov(focal, height);
    let rotation = Quat::look_at_lh(position.clone(), center, up);
    let camera = Camera::new(position, rotation, fov_x, fov_y, glam::vec2(0.5, 0.5));
    let device = &splats.device();

    type AD<B> = Autodiff<B>;

    let means = Tensor::<AD<B>, 2>::from_data(splats.means.to_data(), device);
    let log_scales = Tensor::<AD<B>, 2>::from_data(splats.log_scales.to_data(), device);
    let quats = Tensor::<AD<B>, 2>::from_data(splats.rotation.to_data(), device);
    let sh_coeffs = Tensor::<AD<B>, 3>::from_data(splats.sh_coeffs.to_data(), device);
    let raw_opacity = Tensor::<AD<B>, 1>::from_data(splats.raw_opacity.to_data(), device);

    let means = means.require_grad();

    let ret = <Autodiff<B> as SplatForwardDiff<AD<B>>>::render_splats(
        &camera,
        glam::uvec2(width, height),
        means.into_primitive().tensor(),
        log_scales.into_primitive().tensor(),
        quats.into_primitive().tensor(),
        sh_coeffs.into_primitive().tensor(),
        raw_opacity.into_primitive().tensor(),
        glam::Vec3::ZERO,
    );
}

async fn into_image<B: Backend>(data: Tensor<B, 3>) -> Option<DynamicImage> {
    use image::Rgba32FImage;

    let [height, width, channel] = data.clone().dims();
    assert!(channel == 4);
    assert!(data.dtype() == DType::F32);

    let buf = data
        .clone()
        .into_data_async()
        .await
        .into_vec::<f32>()
        .ok()?;

    let img: DynamicImage = Rgba32FImage::from_raw(width as u32, height as u32, buf)?.into();

    let img: DynamicImage = img.into_rgba8().into();

    Some(img)
}

fn test_ad(device: &WgpuDevice) {
    // Non-AD tensor
    let x = Tensor::<DiffBackend, 1>::from_floats([2.0, 5.0, 1.0], device);
    let y = Tensor::<DiffBackend, 1>::from_floats([10.0], device);

    // Convert to AD tensor
    let x_ad = x.require_grad();
    let y_ad = y.require_grad();

    // Example operation
    let y = x_ad.clone() * (x_ad.clone() + y_ad.clone());
    let loss = y.sum();

    // Backpropagation
    let grads = loss.backward();
    let grad_x = x_ad.grad(&grads).unwrap();
    let grad_y = y_ad.grad(&grads).unwrap();

    warn!("grad_x {}", grad_x);
    warn!("grad_y {}", grad_y);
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

    let device = &WgpuDevice::DefaultDevice;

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

    let (view, aux) = render_splats(
        data.splats.clone(),
        options.width,
        options.height,
        options.position,
        options.center,
        options.up,
        options.fov,
    );

    info!("view {:?}", view);
    info!("aux {:?}", aux);

    let view: Tensor<MainBackend, 3, Float> = Tensor::from_primitive(TensorPrimitive::Float(view));

    let img = into_image(view).await.unwrap();

    info!("saving {:?}", options.output);
    img.save(options.output).unwrap();

    test_ad(device);

    render_splats_diff(
        data.splats,
        options.width,
        options.height,
        options.position,
        options.center,
        options.up,
        options.fov,
    );

    warn!("DONE");
}
