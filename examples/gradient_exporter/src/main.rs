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

// use brush_render_bwd::burn_glue::SplatForwardDiff;
// use burn::backend::Autodiff;
// use burn::backend::wgpu::WgpuDevice;
// use burn::prelude::Backend;
use burn::{
    backend::{Autodiff, wgpu::WgpuDevice},
    prelude::Backend,
    tensor::{Float, Int, Tensor, TensorPrimitive},
};

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Options {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long, default_value_t = 512)]
    width: usize,

    #[arg(short, long, default_value_t = 512)]
    height: usize,
}

async fn load_ply(path: PathBuf, device: WgpuDevice) -> Result<SplatMessage, DeserializeError> {
    info!("loading {:?}", path);
    let mut file = File::open(path)?;
    let mut file_contents = Vec::new();
    file.read_to_end(&mut file_contents)?;
    let cursor = Cursor::new(file_contents);
    load_splat_from_ply(cursor, None, device).await
}

fn render_splats(
    splats: Splats<MainBackend>,
    width: usize,
    height: usize,
) -> (FloatTensor<MainBackend>, RenderAux<MainBackend>) {
    // type DiffBack = Autodiff<MainBackend>;

    // let img_ref = safetensor_to_burn::<DiffBack, 3>(&tensors.tensor("out_img")?, &device);
    // let [h, w, _] = img_ref.dims();

    let fov = std::f64::consts::PI * 0.5;

    let focal = fov_to_focal(fov, width as u32);
    let fov_x = focal_to_fov(focal, width as u32);
    let fov_y = focal_to_fov(focal, height as u32);

    let cam = Camera::new(
        glam::vec3(0.123, 0.456, -8.0),
        glam::Quat::IDENTITY,
        fov_x,
        fov_y,
        glam::vec2(0.5, 0.5),
    );

    let ret = MainBackend::render_splats(
        &cam,
        glam::uvec2(width as u32, height as u32),
        splats.means.val().into_primitive().tensor(),
        splats.log_scales.val().into_primitive().tensor(),
        splats.rotation.val().into_primitive().tensor(),
        splats.sh_coeffs.val().into_primitive().tensor(),
        splats.raw_opacity.val().into_primitive().tensor(),
        glam::Vec3::ZERO,
        false,
    );

    ret
}

// pub trait TensorToImage {
//     fn into_image(self) -> impl Future<Output = usize>;
// }

// impl<B: Backend> TensorToImage for Tensor<B, 3> {
async fn into_image<B: Backend, const D: usize>(data: Tensor<B, D>) -> usize {
    // let [h, w, c] = data.dims();
    // let data_ = data.into_data_async().await.as_bytes().to_vec();
    // let color_model = if c == 3 {
    //     ColorModel::RGB
    // } else {
    //     ColorModel::RGBA
    // };
    // rerun::Image::from_color_model_and_bytes(
    //     ,
    //     [w as u32, h as u32],
    //     color_model,
    //     ChannelDatatype::F32,
    // )
    42
}
// }

// fn tensor_into_image(data: FloatTensor<MainBackend>) -> image::DynamicImage {
// let [h, w, c] = [data.shape[0], data.shape[1], data.shape[2]];
// let [h, w, c] = data.dims();

// let foo = view.clone().into_data_async().await;

// let color_model = if c == 3 {
//     ColorModel::RGB
// } else {
//     ColorModel::RGBA
// };
// rerun::Image::from_color_model_and_bytes(
//     self.into_data_async().await.as_bytes().to_vec(),
//     [w as u32, h as u32],
//     color_model,
//     ChannelDatatype::F32,
// )

// let img: image::DynamicImage = match data.dtype {
//     DType::F32 => {
//         let data = data.into_vec::<f32>().expect("Wrong type");
//         if c == 3 {
//             Rgb32FImage::from_raw(w as u32, h as u32, data)
//                 .expect("Failed to create image from tensor")
//                 .into()
//         } else if c == 4 {
//             Rgba32FImage::from_raw(w as u32, h as u32, data)
//                 .expect("Failed to create image from tensor")
//                 .into()
//         } else {
//             panic!("Unsupported number of channels: {c}");
//         }
//     }
//     _ => panic!("unsupported dtype {:?}", data.dtype),
// };

// img
// }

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

    let (view, aux) = render_splats(data.splats, options.width, options.height);

    // let view: Tensor<MainBackend, 3, Float> = Tensor::from_primitive(view.clone());
    // let view = into_image(view);

    // view.slice()

    warn!("DONE");
}
